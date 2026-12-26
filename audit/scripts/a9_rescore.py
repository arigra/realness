"""AUDIT A9: rescore audit detections (a4_infer.py, CPU fp32, top-200) with the INDEPENDENT metric.
Per checkpoint: primary (top-50, as the pipeline) vs stored JSON; class-agnostic AP; confusion matrix with misses
(one-to-one, Euclidean, as the AP) and the repo's any-detection circular definition; recall per class; score
distributions; signed centre offset of matched detections; per-recording primary; top-K and threshold sensitivity."""
import json, sys, glob
from pathlib import Path
import numpy as np
A = Path("/truenas/home/arigra/permuter/ariGranevich/realness/audit"); RES = A.parent / "results"
sys.path.insert(0, str(A / "scripts"))
from audit_metric import class_ap, primary
z = np.load(A.parent / "data/rd_gate/cache/carrada_val.npz")
b = np.concatenate([[0], np.cumsum(z["n_obj"])]); gts = [z["objs"][b[i]:b[i + 1]] for i in range(len(z["n_obj"]))]
rec = np.array([k.split("/")[0] for k in z["keys"]])
CL = ("pedestrian", "cyclist", "car")


def topk(dets, k):
    return [d[np.argsort(-d[:, 1], kind="stable")[:k]] for d in dets]


def confusion_1to1(dets, thr, rad):
    """Greedy one-to-one, class-AGNOSTIC matching by score (Euclidean); a GT is 'found' if matched; 'called' = the
    matched detection's class. Unmatched GT = missed."""
    M = np.zeros((3, 4), int)          # rows: GT class; cols: called ped, cyc, car, MISSED
    for D, G in zip(dets, gts):
        D = D[D[:, 1] >= thr]; D = D[np.argsort(-D[:, 1], kind="stable")]
        if not len(G):
            continue
        c = np.stack([(G[:, 1] + G[:, 3]) / 2, (G[:, 2] + G[:, 4]) / 2], 1); used = np.zeros(len(G), bool)
        for row in D:
            dist = np.hypot(c[:, 0] - row[2], c[:, 1] - row[3]); dist[used] = np.inf
            k = int(np.argmin(dist))
            if dist[k] <= rad:
                used[k] = True; M[int(G[k, 0]), int(row[0])] += 1
        for k in np.where(~used)[0]:
            M[int(G[k, 0]), 3] += 1
    return M


def confusion_repo(dets, thr, rad):
    """scripts/rd_shortcut_memo.py definition: any detection >= thr within rad (Doppler circular); nearest's class."""
    M = np.zeros((3, 4), int)
    for D, G in zip(dets, gts):
        D = D[D[:, 1] >= thr]
        for g in G:
            cr, cd = (g[1] + g[3]) / 2, (g[2] + g[4]) / 2
            if len(D):
                dd = np.abs(D[:, 3] - cd); dist = np.hypot(D[:, 2] - cr, np.minimum(dd, 64 - dd))
                if dist.min() <= rad:
                    M[int(g[0]), int(D[np.argmin(dist), 0])] += 1; continue
            M[int(g[0]), 3] += 1
    return M


def offsets(dets, rad=4):
    """Signed (det - GT centre) of same-class one-to-one matches at radius 4 (top-50)."""
    out = {c: [] for c in range(3)}
    for D, G in zip(dets, gts):
        for c in range(3):
            d = D[D[:, 0] == c]; d = d[np.argsort(-d[:, 1], kind="stable")]; g = G[G[:, 0] == c]
            if not len(g): continue
            cc = np.stack([(g[:, 1] + g[:, 3]) / 2, (g[:, 2] + g[:, 4]) / 2], 1); used = np.zeros(len(g), bool)
            for row in d:
                dist = np.hypot(cc[:, 0] - row[2], cc[:, 1] - row[3]); dist[used] = np.inf; k = int(np.argmin(dist))
                if dist[k] <= rad:
                    used[k] = True; out[c].append((row[2] - cc[k, 0], row[3] - cc[k, 1]))
    return {CL[c]: {"n": len(v), "mean_dr": float(np.mean([x[0] for x in v])) if v else None, "mean_dd": float(np.mean([x[1] for x in v])) if v else None,
                    "median_abs": float(np.median(np.hypot(*np.array(v).T))) if v else None} for c, v in out.items()}


def process(f):
    name = Path(f).stem; dz = np.load(f); D = list(dz["dets"])
    stored = json.load(open(RES / name.split("__")[0] / "val" / (name.split("__")[1] + ".json")))
    D50 = topk(D, 50)
    p, pr, per = primary(D50, gts)
    r = {"stored_primary": stored["primary"], "audit_primary_cpu_fp32": p, "abs_diff": abs(p - stored["primary"]),
         "per": {f"{CL[c]}@{rr:g}": v for (rr, c), v in per.items()},
         "stored_per": {f"{CL[c]}@{rr:g}": stored[f"centre_ap@{rr:g}/{CL[c]}"] for rr in (1, 2, 4) for c in range(3)},
         "agnostic_ap": {f"@{rr}": class_ap(D50, gts, None, rr, agnostic=True)[0] for rr in (1, 2, 4)},
         "primary_top100": primary(topk(D, 100), gts)[0], "primary_top200": primary(D, gts)[0],
         "primary_circular_doppler": primary(D50, gts, wrap=64)[0],
         "primary_nearest_any": primary(D50, gts, match="nearest_any")[0]}
    for thr in (0.05, 0.1, 0.3):
        for rad in (2, 4):
            r[f"conf_1to1_thr{thr}_r{rad}"] = confusion_1to1(D50, thr, rad).tolist()
            r[f"conf_repo_thr{thr}_r{rad}"] = confusion_repo(D50, thr, rad).tolist()
    r["offsets_r4"] = offsets(D50)
    allsc = np.sort(np.concatenate([d[:, 1] for d in D50]))[::-1]
    for K in (1000, 2000, 4000):                      # calibration-matched: same number of detections per model
        thrK = float(allsc[min(K, len(allsc) - 1)])
        r[f"conf_1to1_topK{K}_r4"] = confusion_1to1(D50, thrK, 4).tolist(); r[f"thr_topK{K}"] = thrK
    # recall per class at r=4 regardless of threshold (one-to-one same-class) -> from class_ap n_tp
    r["recall_sameclass_r4"] = {CL[c]: class_ap(D50, gts, c, 4)[2] / max(1, sum((g[:, 0] == c).sum() for g in gts)) for c in range(3)}
    r["recall_agnostic_r4"] = class_ap(D50, gts, None, 4, agnostic=True)[2] / sum(len(g) for g in gts)
    gm = dz["gtmax"]; gcls = np.concatenate([g[:, 0] for g in gts if len(g)])
    r["gt_heat_r4_by_class"] = {CL[c]: {CL[k]: float(np.median(gm[gcls == c, k, 2])) for k in range(3)} for c in range(3)}
    # score distribution of top detections matched to pedestrians
    r["per_recording_primary"] = {s: primary([D50[i] for i in np.where(rec == s)[0]], [gts[i] for i in np.where(rec == s)[0]])[0] for s in sorted(set(rec))}
    print(f"{name:55s} stored {stored['primary']:.4f} audit {p:.4f} |d|={abs(p-stored['primary']):.4f} agn@4 {r['agnostic_ap']['@4']:.3f} top200 {r['primary_top200']:.4f} circ {r['primary_circular_doppler']:.4f} any {r['primary_nearest_any']:.4f}")
    return name, r


if __name__ == "__main__":
    from multiprocessing import Pool
    files = sorted(glob.glob(str(A / "out/dets_gpu/*.npz")))
    with Pool(4) as pool:
        res = dict(pool.map(process, files))
    (A / "out/a9_rescore.json").write_text(json.dumps(res, indent=1))
