"""AUDIT: independent class-aware centre AP (no project imports).
dets: list per frame of (k, >=4) arrays [cls, score, r, d, ...]; gts: list per frame of (m, 5) [cls, r1, d1, r2, d2].
match = "nearest_unmatched" (default: each det, by descending score, takes the nearest still-unmatched same-class GT
within radius) or "nearest_any" (COCO-like: nearest same-class GT within radius; if already taken -> FP).
wrap: None (Euclidean) or D (circular Doppler distance). AP = all-point interpolated (precision envelope)."""
import numpy as np


def ap_from_tp(scores, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(tp, float)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [rec[-1] if len(rec) else 0.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _dist(dr, dd, wrap):
    if wrap:
        dd = np.minimum(np.abs(dd), wrap - np.abs(dd))
    return np.hypot(dr, dd)


def class_ap(dets, gts, cls, radius, match="nearest_unmatched", wrap=None, top_k=None, min_score=0.0, agnostic=False):
    allrows = []
    n_gt = 0
    for f, (D, G) in enumerate(zip(dets, gts)):
        G = np.asarray(G).reshape(-1, 5)
        g = G if agnostic else G[G[:, 0] == cls]
        n_gt += len(g)
        D = np.asarray(D)
        if len(D):
            if top_k is not None:
                D = D[np.argsort(-D[:, 1], kind="stable")[:top_k]]
            D = D[D[:, 1] > min_score]
            d = D if agnostic else D[D[:, 0] == cls]
            for row in d:
                allrows.append((row[1], f, row[2], row[3]))
    # global sort by score (ties: stable, frame order)
    allrows.sort(key=lambda x: -x[0])
    taken = {}
    scores, tp = [], []
    gcache = {}
    for s, f, r, d in allrows:
        if f not in gcache:
            G = np.asarray(gts[f]).reshape(-1, 5)
            g = G if agnostic else G[G[:, 0] == cls]
            gcache[f] = np.stack([(g[:, 1] + g[:, 3]) / 2, (g[:, 2] + g[:, 4]) / 2], 1) if len(g) else np.zeros((0, 2))
            taken[f] = np.zeros(len(g), bool)
        c = gcache[f]
        hit = False
        if len(c):
            dist = _dist(c[:, 0] - r, c[:, 1] - d, wrap)
            if match == "nearest_unmatched":
                dist = np.where(taken[f], np.inf, dist)
                k = int(np.argmin(dist))
                if dist[k] <= radius:
                    taken[f][k] = True; hit = True
            else:
                k = int(np.argmin(dist))
                if dist[k] <= radius and not taken[f][k]:
                    taken[f][k] = True; hit = True
        scores.append(s); tp.append(hit)
    return ap_from_tp(scores, tp, n_gt), n_gt, int(np.sum(tp))


def primary(dets, gts, radii=(1, 2, 4), classes=(0, 1, 2), **kw):
    per = {}
    for r in radii:
        for c in classes:
            per[(r, c)] = class_ap(dets, gts, c, r, **kw)[0]
    per_r = {r: float(np.nanmean([per[(r, c)] for c in classes])) for r in radii}
    return float(np.mean(list(per_r.values()))), per_r, per
