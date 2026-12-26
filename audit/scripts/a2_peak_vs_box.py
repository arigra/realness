"""AUDIT A2: where is the signal peak relative to the supervised box, per set and class, vs REAL train/val labels?
Peak = argmax of frame t inside the inclusive box (independent numpy). Also: box extents vs real.
If patch sets copy the REAL convention (box centre - peak) and simobj does not, the patch gain on real-val centre AP
can come from supervision geometry, not appearance."""
import json, sys
from pathlib import Path
import numpy as np

SIM = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
REAL = Path("/truenas/home/arigra/permuter/ariGranevich/realness/data/rd_gate/cache")
SETS = {"real_scene_simobj": SIM / "coherent_step7/real_scene_simobj/rd_task",
        "real_scene_patch": SIM / "coherent_step6/real_scene_patch/rd_task",
        "real_scene_patch_all": SIM / "coherent_step7/real_scene_patch_all/rd_task",
        "real_bg_simobj": SIM / "coherent_step8/real_bg_simobj/rd_task",
        "real_bg_patch_all": SIM / "gap_ladder/real_bg_patch_all/rd_task",
        "real_patch_shuffled": SIM / "gap_ladder/real_patch_shuffled/rd_task",
        "coherent": SIM / "coherent/rd_task"}
CLS = ("pedestrian", "cyclist", "car")
OUT = Path(__file__).resolve().parents[1] / "out"
MAXS = 3000   # samples with objects examined per set (deterministic first-N for speed)


def analyse(rd, sidx, n_obj, objs):
    b = np.concatenate([[0], np.cumsum(n_obj)])
    rows = {c: [] for c in range(3)}
    done = 0
    for i in range(len(n_obj)):
        if n_obj[i] == 0:
            continue
        x = np.asarray(rd[sidx[i]])
        for o in objs[b[i]:b[i + 1]]:
            c, r1, d1, r2, d2 = map(int, o)
            sub = x[r1:r2 + 1, d1:d2 + 1]
            pi, pj = np.unravel_index(np.argmax(sub), sub.shape)
            rows[c].append(((r1 + r2) / 2 - (r1 + pi), (d1 + d2) / 2 - (d1 + pj), r2 - r1 + 1, d2 - d1 + 1))
        done += 1
        if done >= MAXS:
            break
    out = {}
    for c, v in rows.items():
        v = np.array(v, float)
        if not len(v):
            continue
        off = np.hypot(v[:, 0], v[:, 1])
        out[CLS[c]] = {"n": int(len(v)), "ctr_minus_peak_r_mean": float(v[:, 0].mean()), "ctr_minus_peak_d_mean": float(v[:, 1].mean()),
                       "abs_offset_median": float(np.median(off)), "abs_offset_mean": float(off.mean()),
                       "abs_offset_p90": float(np.percentile(off, 90)), "pct_offset_le1": float(100 * (off <= 1).mean()),
                       "ext_r_median": float(np.median(v[:, 2])), "ext_d_median": float(np.median(v[:, 3])),
                       "ext_r_iqr": [float(np.percentile(v[:, 2], 25)), float(np.percentile(v[:, 2], 75))],
                       "ext_d_iqr": [float(np.percentile(v[:, 3], 25)), float(np.percentile(v[:, 3], 75))]}
    return out


res = {}
for split in ("train", "val"):
    z = np.load(REAL / f"carrada_{split}.npz", mmap_mode="r")
    res[f"REAL_{split}"] = analyse(z["rd"], z["sample_idx"], z["n_obj"], z["objs"])
for name, p in SETS.items():
    if not (p / "train.npz").exists():
        print("missing", p); continue
    z = np.load(p / "train.npz", mmap_mode="r")
    res[name] = analyse(z["rd"], z["sample_idx"], z["n_obj"], z["objs"])
(OUT / "a2_peak_vs_box.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k)
    for c, s in v.items():
        print(f"  {c:10s} n={s['n']:5d} ctr-peak mean (r,d)=({s['ctr_minus_peak_r_mean']:+.2f},{s['ctr_minus_peak_d_mean']:+.2f}) |off| med={s['abs_offset_median']:.2f} mean={s['abs_offset_mean']:.2f} p90={s['abs_offset_p90']:.2f} <=1cell={s['pct_offset_le1']:.0f}%  ext med (r,d)=({s['ext_r_median']:.0f},{s['ext_d_median']:.0f}) IQR r{s['ext_r_iqr']} d{s['ext_d_iqr']}")
