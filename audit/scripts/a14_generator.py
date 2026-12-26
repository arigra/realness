"""AUDIT A14: do DiT samples contain the requested objects? Signal-only (no detector). Each gen_real_scenes / gen_nN
sample is paired with the REAL train frame whose CARRADA object list conditioned it (key = .../<seq>/<frame>); both
in the same normalised units (1 dB = 1/81.49). Per object (CARRADA box): contrast = box max - median of a ring
(box grown by 6 cells, box excluded); peak offset from box centre; peak displacement gen vs real; -6 dB spread
(range, Doppler) around the peak; temporal: peak jump between frames t-1 and t. Missing = contrast below the
5th percentile of REAL contrast of that class. Hallucination: 3x3 local maxima > real off-box 99.9th pct, >= 4 cells
outside every box, per frame (gen vs its paired real frame). Copy check: whole-map Pearson r gen vs its source frame."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path("/truenas/home/arigra/permuter/ariGranevich/realness"); A = REPO / "audit"
DIT = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada/dit_gen")
SIM = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
DB = 1 / (119.08313902425246 - 37.59535773996415)
real = np.load(REPO / "data/rd_gate/cache/carrada_train.npz"); real = {k: real[k] for k in real.files}
rkeys = {k: i for i, k in enumerate(real["keys"])}; rb = np.concatenate([[0], np.cumsum(real["n_obj"])])
CL = ("pedestrian", "cyclist", "car"); rng = np.random.default_rng(0)


def obj_stats(x, o, prev=None):
    c, r1, d1, r2, d2 = map(int, o)
    sub = x[r1:r2 + 1, d1:d2 + 1]; pi, pj = np.unravel_index(np.argmax(sub), sub.shape); pr, pd = r1 + pi, d1 + pj
    R1, R2, D1, D2 = max(0, r1 - 6), min(255, r2 + 6), max(0, d1 - 6), min(63, d2 + 6)
    ring = x[R1:R2 + 1, D1:D2 + 1].copy(); ring[r1 - R1:r2 - R1 + 1, d1 - D1:d2 - D1 + 1] = np.nan
    con = (sub.max() - np.nanmedian(ring)) / DB
    row = x[pr]; col = x[:, pd]; thr = x[pr, pd] - 6 * DB
    def run(v, i):
        a = i
        while a > 0 and v[a - 1] >= thr: a -= 1
        b = i
        while b < len(v) - 1 and v[b + 1] >= thr: b += 1
        return b - a + 1
    out = {"cls": c, "contrast_db": float(con), "peak": (int(pr), int(pd)), "off_r": pr - (r1 + r2) / 2, "off_d": pd - (d1 + d2) / 2,
           "spread_d": run(row, pd), "spread_r": run(col, pr)}
    if prev is not None:
        sp = prev[r1:r2 + 1, d1:d2 + 1]; qi, qj = np.unravel_index(np.argmax(sp), sp.shape); out["jump"] = float(np.hypot(qi - pi, qj - pj))
    return out


def offbox_peaks(x, objs, q):
    m = np.ones_like(x, bool)
    for o in objs: m[max(0, o[1] - 4):o[3] + 5, max(0, o[2] - 4):o[4] + 5] = False
    m[:, 30:35] = False                                  # exclude the static zero-Doppler stripe (bins 30-34)
    from numpy.lib.stride_tricks import sliding_window_view as sw
    p = np.pad(x, 1, mode="edge"); mx = sw(p, (3, 3)).max((-1, -2))
    return int(((x == mx) & (x > q) & m).sum())


# real off-box 99.9th percentile (train frames with objects; stripe excluded)
vals = []
for i in rng.choice(len(real["sample_idx"]), 300, replace=False):
    x = np.asarray(real["rd"][real["sample_idx"][i]]); m = np.ones_like(x, bool); m[:, 30:35] = False
    for o in real["objs"][rb[i]:rb[i + 1]]: m[max(0, o[1] - 4):o[3] + 5, max(0, o[2] - 4):o[4] + 5] = False
    vals.append(x[m])
Q = float(np.percentile(np.concatenate(vals), 99.9))
res = {"offbox_threshold_norm": Q}
for name in ("gen_real_scenes", "gen_n25", "gen_n50", "gen_n100", "gen_n250"):
    z = np.load(DIT / name / "rd_task/train.npz"); z = {k: z[k] for k in z.files}; b = np.concatenate([[0], np.cumsum(z["n_obj"])])
    idx = [i for i in range(len(z["n_obj"])) if z["n_obj"][i] > 0]
    idx = rng.choice(idx, min(500, len(idx)), replace=False)
    G, Rr, hal_g, hal_r, corr, disp = [], [], [], [], [], []
    for i in idx:
        key = "/".join(str(z["keys"][i]).split("/")[-2:])
        if key not in rkeys: continue
        j = rkeys[key]; og = np.asarray(z["objs"][b[i]:b[i + 1]]); orr = np.asarray(real["objs"][rb[j]:rb[j + 1]])
        if len(og) != len(orr) or not (og == orr).all(): res.setdefault(f"{name}_label_mismatch", 0); res[f"{name}_label_mismatch"] += 1; continue
        t, tr = z["sample_idx"][i], real["sample_idx"][j]
        xg, xr = np.asarray(z["rd"][t]), np.asarray(real["rd"][tr]); pg, pr_ = np.asarray(z["rd"][t - 1]), np.asarray(real["rd"][tr - 1])
        for o in og:
            sg, sr = obj_stats(xg, o, pg), obj_stats(xr, o, pr_); G.append(sg); Rr.append(sr); disp.append(np.hypot(sg["peak"][0] - sr["peak"][0], sg["peak"][1] - sr["peak"][1]))
        hal_g.append(offbox_peaks(xg, og, Q)); hal_r.append(offbox_peaks(xr, orr, Q)); corr.append(float(np.corrcoef(xg.ravel(), xr.ravel())[0, 1]))
    out = {"samples": len(hal_g), "objects": len(G)}
    for c in range(3):
        g = [s for s in G if s["cls"] == c]; r = [s for s in Rr if s["cls"] == c]
        if not g: continue
        rc = np.array([s["contrast_db"] for s in r]); gc = np.array([s["contrast_db"] for s in g]); thr5 = np.percentile(rc, 5)
        dd = np.array([d for d, s in zip(disp, G) if s["cls"] == c])
        out[CL[c]] = {"n": len(g), "contrast_db_median_gen_real": [float(np.median(gc)), float(np.median(rc))],
                      "missing_rate_gen": float((gc < thr5).mean()), "missing_rate_real_by_construction": 0.05,
                      "missing_rate_gen_lt_3db": float((gc < 3).mean()), "missing_rate_real_lt_3db": float((rc < 3).mean()),
                      "peak_displacement_gen_vs_real_median": float(np.median(dd)), "pct_disp_gt4": float((dd > 4).mean()),
                      "spread_d_median_gen_real": [float(np.median([s["spread_d"] for s in g])), float(np.median([s["spread_d"] for s in r]))],
                      "spread_r_median_gen_real": [float(np.median([s["spread_r"] for s in g])), float(np.median([s["spread_r"] for s in r]))],
                      "off_r_mean_gen_real": [float(np.mean([s["off_r"] for s in g])), float(np.mean([s["off_r"] for s in r]))],
                      "jump_median_gen_real": [float(np.median([s["jump"] for s in g])), float(np.median([s["jump"] for s in r]))]}
    out["offbox_peaks_per_frame_gen_real"] = [float(np.mean(hal_g)), float(np.mean(hal_r))]
    out["map_corr_gen_vs_source_median"] = float(np.median(corr))
    res[name] = out; print(name, json.dumps(out)[:1500], flush=True)
(A / "out/a14_generator.json").write_text(json.dumps(res, indent=1))
