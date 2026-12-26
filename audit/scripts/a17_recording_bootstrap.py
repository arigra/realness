"""AUDIT A17: recording-level uncertainty on real val (6 recordings) from the audit's own detections.
Per model, per (class, radius): each top-50 detection's TP flag (frame-local greedy matching, as the metric) is fixed,
so any re-weighting of recordings gives the AP by weighted cumulative sums. Cluster bootstrap (2,000 resamples of the
6 recordings) and leave-one-recording-out for the seed-mean difference of model pairs."""
import json, glob, sys
from pathlib import Path
import numpy as np
A = Path("/truenas/home/arigra/permuter/ariGranevich/realness/audit")
z = np.load(A.parent / "data/rd_gate/cache/carrada_val.npz")
b = np.concatenate([[0], np.cumsum(z["n_obj"])]); gts = [z["objs"][b[i]:b[i + 1]] for i in range(len(z["n_obj"]))]
recs = sorted({k.split("/")[0] for k in z["keys"]}); frec = np.array([recs.index(k.split("/")[0]) for k in z["keys"]])
NG = np.zeros((3, len(recs)))
for f, g in enumerate(gts):
    for c in range(3): NG[c, frec[f]] += (g[:, 0] == c).sum()


def tp_table(dets):
    T = {}
    for c in range(3):
        for rad in (1, 2, 4):
            sc, tp, rr = [], [], []
            for f, (D, G) in enumerate(zip(dets, gts)):
                d = D[D[:, 0] == c]; d = d[np.argsort(-d[:, 1], kind="stable")]; g = G[G[:, 0] == c]
                cc = np.stack([(g[:, 1] + g[:, 3]) / 2, (g[:, 2] + g[:, 4]) / 2], 1) if len(g) else np.zeros((0, 2)); used = np.zeros(len(g), bool)
                for row in d:
                    hit = False
                    if len(g):
                        dist = np.hypot(cc[:, 0] - row[2], cc[:, 1] - row[3]); dist[used] = np.inf; k = int(np.argmin(dist))
                        if dist[k] <= rad: used[k] = True; hit = True
                    sc.append(row[1]); tp.append(hit); rr.append(frec[f])
            o = np.argsort(-np.array(sc), kind="stable")
            T[(c, rad)] = (np.array(tp, float)[o], np.array(rr)[o])
    return T


def primary_w(T, w):
    aps = {1: [], 2: [], 4: []}
    for (c, rad), (tp, rr) in T.items():
        ng = (NG[c] * w).sum()
        if ng == 0: continue
        ww = w[rr]; ctp = np.cumsum(tp * ww); cfp = np.cumsum((1 - tp) * ww)
        rec = ctp / ng; prec = ctp / np.maximum(ctp + cfp, 1e-12); env = np.maximum.accumulate(prec[::-1])[::-1]
        prev = np.concatenate([[0], rec[:-1]]); aps[rad].append(float(np.sum((rec - prev) * env)))
    return float(np.mean([np.mean(v) for v in aps.values()]))


tabs = {}
for f in sorted(glob.glob(str(A / "out/dets_gpu/*.npz"))):
    name = Path(f).stem.split("__")[1].replace("_unet_lr0.001_e200", "")
    D = [d[np.argsort(-d[:, 1], kind="stable")[:50]] for d in np.load(f)["dets"]]
    tabs[name] = tp_table(D)
groups = {}
for k in tabs: groups.setdefault(k.rsplit("_s", 1)[0], []).append(k)
rng = np.random.default_rng(0); W = [np.bincount(rng.integers(0, 6, 6), minlength=6).astype(float) for _ in range(2000)]
full = {k: primary_w(T, np.ones(6)) for k, T in tabs.items()}
PAIRS = [("real_scene_simobj", "real_scene_patch_all"), ("coherent", "real_scene_simobj"), ("real_patch_shuffled", "real_scene_patch_all"),
         ("real_scene_patch_all", "real_bg_patch_all"), ("real_bg_patch_all", "real"), ("tuned", "coherent"), ("coherent", "gen_real_scenes"),
         ("real_scene_simobj", "real_scene_patch")]
res = {"recordings": recs, "full_primary": full, "pairs": {}}
for a, bb in PAIRS:
    if a not in groups or bb not in groups: continue
    def diff(w): return np.mean([primary_w(tabs[k], w) for k in groups[bb]]) - np.mean([primary_w(tabs[k], w) for k in groups[a]])
    d0 = diff(np.ones(6)); boot = np.array([diff(w) for w in W]); loro = [diff(np.where(np.arange(6) == i, 0.0, 1.0)) for i in range(6)]
    res["pairs"][f"{a}->{bb}"] = {"seeds": [len(groups[a]), len(groups[bb])], "diff": d0, "recording_boot_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                  "p_boot_le0": float((boot <= 0).mean()), "loro": loro, "loro_sign_stable": bool(all(np.sign(x) == np.sign(d0) for x in loro))}
    print(f"{a}->{bb} seeds {len(groups[a])}/{len(groups[bb])} diff {d0:+.3f} rec-boot CI [{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}] LORO {[round(x,3) for x in loro]}")
(A / "out/a17_recording_bootstrap.json").write_text(json.dumps(res, indent=1))
