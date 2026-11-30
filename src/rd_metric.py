"""The common RD metric (pre-registered in docs/notes/rd_gate_prereg.md).

Detections, per frame: (k, 8) array [cls, score, r, d, r1, d1, r2, d2] (centre and inclusive box, in cells).
Ground truth, per frame: (m, 5) array [cls, r1, d1, r2, d2]; its centre is the box centre.

- Centre AP at radius rho: per class, detections of that class are matched per frame from the highest score
  down to the nearest still-unmatched object of the same class whose centre is within rho cells (Euclidean
  in (range, Doppler) cells; Doppler distance wraps only if `doppler_period` is given). AP is all-point
  interpolated over the whole split (VOC style), not averaged per frame.
- Box AP at IoU t: the same, matching to the unmatched same-class box of highest IoU >= t. IoU of inclusive
  cell boxes: a box [r1, r2] covers r1 - 0.5 .. r2 + 0.5.
- Class mean: mean over classes that have at least one object in the split.
- Primary score: the class mean of centre AP, averaged over radii (1, 2, 4).
"""
import numpy as np

RADII = (1.0, 2.0, 4.0)
IOUS = (0.1, 0.3, 0.5)


def gt_centres(gt):
    return np.stack([(gt[:, 1] + gt[:, 3]) / 2.0, (gt[:, 2] + gt[:, 4]) / 2.0], 1) if len(gt) else \
        np.zeros((0, 2))


def _centre_dist(c, centres, doppler_period):
    dd = centres[:, 1] - c[1]
    if doppler_period:
        dd = (dd + doppler_period / 2) % doppler_period - doppler_period / 2
    return np.hypot(centres[:, 0] - c[0], dd)


def box_iou(box, boxes):
    """IoU of one inclusive box [r1, d1, r2, d2] with (m, 4) boxes."""
    ir = np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]) + 1
    idd = np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]) + 1
    inter = np.clip(ir, 0, None) * np.clip(idd, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0] + 1) * (b[..., 3] - b[..., 1] + 1)
    return inter / (area(box) + area(boxes) - inter)


def _ap(scored, n_true):
    """All-point interpolated AP from (score, is_tp) pairs."""
    if n_true == 0:
        return float("nan")
    if not scored:
        return 0.0
    s = np.array(scored, dtype=float)
    order = np.argsort(-s[:, 0], kind="stable")
    tp = s[order, 1]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_true, ctp / (ctp + cfp)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - prev) * env))


def class_ap(dets, gts, cls, kind, thr, doppler_period=None):
    """AP of one class. kind: 'centre' (thr = radius in cells) or 'box' (thr = IoU)."""
    scored, n_true = [], 0
    for det, gt in zip(dets, gts):
        g = gt[gt[:, 0] == cls] if len(gt) else gt
        n_true += len(g)
        d = det[det[:, 0] == cls] if len(det) else det
        if not len(d):
            continue
        d = d[np.argsort(-d[:, 1], kind="stable")]
        used = np.zeros(len(g), bool)
        centres, boxes = gt_centres(g), g[:, 1:5].astype(float)
        for row in d:
            hit = -1
            if len(g):
                if kind == "centre":
                    q = _centre_dist(row[2:4], centres, doppler_period)
                    q[used] = np.inf
                    j = int(np.argmin(q))
                    hit = j if q[j] <= thr else -1
                else:
                    q = box_iou(row[4:8], boxes)
                    q[used] = -1.0
                    j = int(np.argmax(q))
                    hit = j if q[j] >= thr else -1
            if hit >= 0:
                used[hit] = True
            scored.append((row[1], hit >= 0))
    return _ap(scored, n_true)


def evaluate(dets, gts, classes, doppler_period=None, radii=RADII, ious=IOUS):
    """All scores of a split. Returns a flat dict; 'primary' is the gate score."""
    assert len(dets) == len(gts)
    dets = [np.asarray(d, float).reshape(-1, 8) for d in dets]
    gts = [np.asarray(g, float).reshape(-1, 5) for g in gts]
    out = {"n_frames": len(gts), "n_objects": int(sum(len(g) for g in gts))}
    for k, name in enumerate(classes):
        out[f"n_{name}"] = int(sum((g[:, 0] == k).sum() for g in gts))
    means = []
    for kind, thrs in (("centre", radii), ("box", ious)):
        for t in thrs:
            per = [class_ap(dets, gts, k, kind, t, doppler_period) for k in range(len(classes))]
            for name, ap in zip(classes, per):
                out[f"{kind}_ap@{t:g}/{name}"] = ap
            out[f"{kind}_ap@{t:g}"] = float(np.nanmean(per))
            if kind == "centre":
                means.append(out[f"{kind}_ap@{t:g}"])
    out["primary"] = float(np.mean(means))
    return out
