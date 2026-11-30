"""Official detectors projected to RD objects, scored with src/rd_metric.py (pre-registration:
docs/notes/rd_gate_prereg.md).

TMVA-Net (CARRADA) outputs per-pixel class probabilities P (4, 256, 64): background, pedestrian, cyclist, car.
Objects, per class c (8-connected components, Doppler not wrapped, as in CARRADA's labels):
- region: mode 'argmax' -> pixels where argmax P == c (the decision behind the paper's mIoU);
          mode 'thr<tau>' -> pixels where P_c >= tau (gives low-confidence objects, a fuller AP curve)
- components: 8-connected, after joining fragments of the same class that are within 2 * join[c] cells
  (labels of the region dilated by a (2 join + 1)^2 square, restricted back to the region)
- dropped if smaller than min_size pixels
- score: mean or max of P_c over the component
- centre: 'box' -> centre of the box below; 'weighted' -> P_c-weighted centroid
- box: the component's bounding box shrunk by 2 cells on every side; a side touching the map border is not
  shrunk. A box never shrinks below one cell.

Why join and the box centre (found in verification, 2026-11-30, docs/notes/rd_gate_prereg.md): CARRADA's dense
RD masks, which TMVA-Net learnt to output, are mostly the boxes with a symmetric 2-cell margin (83% of val
objects; 1 cell or 2/1 for most others) but are often split into fragments (16% of val objects; cars most), and
their pixel mass is not centred on the box. Fed the ground-truth masks themselves, plain components with the
centroid score only 0.70 (primary). So join[c] is calibrated per class on the val ground-truth masks (labels only,
no TMVA-Net output) to maximise that round trip, and the centre type is one more val-selected variant.
The variant (mode, score, min_size, centre) is chosen on val only, to maximise TMVA-Net's own primary score.
"""
import itertools

import numpy as np
from scipy import ndimage

SHRINK = 2
EIGHT = np.ones((3, 3), bool)
JOINS = (0, 1, 2, 3, 4, 6, 8)
VARIANTS = [dict(mode=m, score=s, min_size=k, centre=c)
            for m, s, k, c in itertools.product(("argmax", "thr0.3", "thr0.5"), ("mean", "max"), (1, 4),
                                                ("box", "weighted"))]


def variant_name(v):
    return f"{v['mode']}_{v['score']}_min{v['min_size']}_{v['centre']}"


def _components(region, join):
    if not join:
        return ndimage.label(region, structure=EIGHT)
    big = ndimage.binary_dilation(region, structure=np.ones((2 * join + 1, 2 * join + 1), bool))
    lab, n = ndimage.label(big, structure=EIGHT)
    return lab * region, n


def _shrink(lo, hi, n):
    a = lo if lo == 0 else lo + SHRINK
    b = hi if hi == n - 1 else hi - SHRINK
    if a > b:
        a = b = (lo + hi) // 2
    return a, b


def seg_to_objects(p, mode="argmax", score="mean", min_size=1, centre="weighted", join=None):
    """p (C, R, D) probabilities, channel 0 = background -> (k, 8) [cls, score, r, d, r1, d1, r2, d2],
    cls 0-based without background. join: per object class (0-based) join radius in cells, default 0."""
    n_cls, n_r, n_d = p.shape
    arg = p.argmax(0) if mode == "argmax" else None
    out = []
    for c in range(1, n_cls):
        region = arg == c if mode == "argmax" else p[c] >= float(mode[3:])
        lab, n = _components(region, (join or {}).get(c - 1, 0))
        if n == 0:
            continue
        for k, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is None:
                continue
            m = lab[sl] == k
            if m.sum() < min_size:
                continue
            w = p[c][sl] * m
            rr, dd = np.mgrid[sl[0], sl[1]]
            s = float(w.sum() / m.sum()) if score == "mean" else float(w.max())
            r, d = float((w * rr).sum() / w.sum()), float((w * dd).sum() / w.sum())
            r1, r2 = _shrink(sl[0].start, sl[0].stop - 1, n_r)
            d1, d2 = _shrink(sl[1].start, sl[1].stop - 1, n_d)
            if centre == "box":
                r, d = (r1 + r2) / 2, (d1 + d2) / 2
            out.append([c - 1, s, r, d, r1, d1, r2, d2])
    return np.array(out, dtype=float).reshape(-1, 8)


def onehot(mask, n_cls=4):
    """(R, D) class indices -> (C, R, D) float one-hot, a 'perfect segmentation'."""
    return np.eye(n_cls, dtype=np.float32)[mask].transpose(2, 0, 1)


def calibrate_join(masks, gts, n_classes):
    """Per class, the join radius whose objects from the ground-truth masks (argmax, box centre) best recover
    the ground-truth boxes: class mean centre AP over the metric radii. Returns ({cls: join}, table)."""
    from src.rd_metric import RADII, class_ap
    table = {}
    for j in JOINS:
        dets = [seg_to_objects(onehot(m), "argmax", "mean", 1, "box", {c: j for c in range(n_classes)})
                for m in masks]
        table[j] = [float(np.mean([class_ap(dets, gts, c, "centre", r) for r in RADII])) for c in range(n_classes)]
    best = {c: max(JOINS, key=lambda j: (table[j][c], -j)) for c in range(n_classes)}
    return best, table


def miou(probs, masks, n_cls=4):
    """MVRSS-style mean IoU (background included) from probabilities and one-hot masks, both (N, C, R, D)."""
    conf = np.zeros((n_cls, n_cls), np.int64)
    for p, m in zip(probs, masks):
        conf += np.bincount(m.argmax(0).ravel() * n_cls + p.argmax(0).ravel(),
                            minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    iou = np.diag(conf) / (conf.sum(1) + conf.sum(0) - np.diag(conf))
    return float(np.mean(np.nan_to_num(iou))), np.nan_to_num(iou)
