"""Target-to-signal alignment of the supervision-ablation conditions (docs/notes/supervision_ablation_prereg.md, data
check). Train split, the labelled frame of each sample (rd[sample_idx]); the same 2,000 samples with objects for the six
synthetic conditions (identical structure), 2,000 random samples with objects for real train.

Per object (box = (cls, r1, d1, r2, d2), inclusive):
  dist      distance (cells) from the box centre to the in-box signal peak (argmax inside the box)
  energy    fraction of above-floor linear energy inside the box: window = box centre +-12 range, +-8 Doppler cells
            (clipped); floor = median linear power of the window outside the box; excess = max(P - floor, 0)
  outside   the maximum of the box grown by 3 cells (clipped) lies outside the box
Flag (pre-registered): condition x class median dist > real train's + 1 cell, or outside share > real's + 5 points.
-> results/rd_ablation/alignment.json

    python scripts/rd_ablation_alignment.py
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CUR = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
DB_PER_UNIT = 119.08313902425246 - 37.59535773996415          # MVRSS normalisation: 1 unit = 81.49 dB
COND = {"simobj": CUR / "coherent_step7/real_scene_simobj/rd_task", "patch": CUR / "coherent_step6/real_scene_patch/rd_task",
        "patch_all": CUR / "coherent_step7/real_scene_patch_all/rd_task", "E1": CUR / "ablation/abl_E1/rd_task",
        "E2": CUR / "ablation/abl_E2/rd_task", "patch_simboxes": CUR / "ablation/abl_patch_simboxes/rd_task",
        "real_train": REPO / "data/rd_gate/cache"}
CL = ("pedestrian", "cyclist", "car")
N = 2000


def load(name):
    p = COND[name] / ("carrada_train.npz" if name == "real_train" else "train.npz")
    z = np.load(p)
    return z["rd"], z["sample_idx"], z["n_obj"], z["objs"]


def per_object(x, o):
    _, r1, d1, r2, d2 = map(int, o)
    sub = x[r1:r2 + 1, d1:d2 + 1]
    pi, pj = np.unravel_index(np.argmax(sub), sub.shape)
    cr, cd = (r1 + r2) / 2, (d1 + d2) / 2
    dist = float(np.hypot(r1 + pi - cr, d1 + pj - cd))
    R0, R1 = max(0, int(np.floor(cr)) - 12), min(x.shape[0] - 1, int(np.ceil(cr)) + 12)
    D0, D1 = max(0, int(np.floor(cd)) - 8), min(x.shape[1] - 1, int(np.ceil(cd)) + 8)
    R0, D0, R1, D1 = min(R0, r1), min(D0, d1), max(R1, r2), max(D1, d2)
    w = 10 ** (x[R0:R1 + 1, D0:D1 + 1].astype(np.float64) * DB_PER_UNIT / 10)
    inb = np.zeros(w.shape, bool)
    inb[r1 - R0:r2 - R0 + 1, d1 - D0:d2 - D0 + 1] = True
    floor = np.median(w[~inb]) if (~inb).any() else 0.0
    ex = np.maximum(w - floor, 0)
    energy = float(ex[inb].sum() / ex.sum()) if ex.sum() > 0 else float("nan")
    G0, G1, H0, H1 = max(0, r1 - 3), min(x.shape[0] - 1, r2 + 3), max(0, d1 - 3), min(x.shape[1] - 1, d2 + 3)
    g = x[G0:G1 + 1, H0:H1 + 1]
    gi, gj = np.unravel_index(np.argmax(g), g.shape)
    outside = not (r1 <= G0 + gi <= r2 and d1 <= H0 + gj <= d2)
    return dist, energy, outside


rng = np.random.default_rng(0)
res = {}
syn_idx = None
for name in COND:
    rd, sidx, n_obj, objs = load(name)
    b = np.concatenate([[0], np.cumsum(n_obj)])
    with_obj = np.flatnonzero(n_obj > 0)
    if name == "real_train":
        idx = np.sort(rng.choice(with_obj, min(N, len(with_obj)), replace=False))
    else:
        if syn_idx is None:
            syn_idx = np.sort(rng.choice(with_obj, min(N, len(with_obj)), replace=False))
        idx = syn_idx
    rows = []
    for i in idx:
        x = rd[sidx[i]]
        for o in objs[b[i]:b[i + 1]]:
            rows.append((int(o[0]), *per_object(x, o), int(o[3] - o[1] + 1), int(o[4] - o[2] + 1)))
    a = np.array(rows, float)
    out = {"samples": int(len(idx)), "objects": int(len(a))}
    for k, c in enumerate(CL):
        m = a[a[:, 0] == k]
        out[c] = {"n": int(len(m)), "dist_median": float(np.median(m[:, 1])), "dist_mean": float(m[:, 1].mean()),
                  "dist_p90": float(np.percentile(m[:, 1], 90)), "energy_in_box_median": float(np.nanmedian(m[:, 2])),
                  "energy_in_box_mean": float(np.nanmean(m[:, 2])), "peak_outside_share": float(m[:, 3].mean()),
                  "box_median_range_x_doppler": [float(np.median(m[:, 4])), float(np.median(m[:, 5]))]}
    res[name] = out
    print(name, json.dumps({c: {k: round(v, 3) if isinstance(v, float) else v for k, v in out[c].items()} for c in CL}), flush=True)

flags = []
for name in COND:
    if name == "real_train":
        continue
    for c in CL:
        d = res[name][c]["dist_median"] - res["real_train"][c]["dist_median"]
        o = res[name][c]["peak_outside_share"] - res["real_train"][c]["peak_outside_share"]
        if d > 1 or o > 0.05:
            flags.append({"condition": name, "class": c, "dist_median_minus_real": round(d, 3),
                          "outside_share_minus_real": round(o, 4)})
res["flags_systematic_misalignment"] = flags
res["rule"] = "median dist > real train + 1 cell, or peak-outside share > real train + 5 points (pre-registered)"
p = REPO / "results/rd_ablation/alignment.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(res, indent=1))
print("FLAGS", json.dumps(flags, indent=0))
