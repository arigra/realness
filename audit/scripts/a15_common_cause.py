"""AUDIT A15 (Ari's common-cause hypothesis for the DiT-family FID-utility correlation).
(a) Object-signal statistics per class at the LABELLED positions of each set's own training maps, box-convention-free:
    peak = max within 2 cells of the box centre; floor = median of the annulus 8..14 cells from the centre (Doppler
    circular, zero-Doppler stripe bins 30-34 excluded); peak_above_floor_db; extent = -6 dB run lengths (range,
    Doppler) through the peak; contrast_db = peak - frame median. Sets: 7 DiT sets, real train, coherent.
(b) Spearman of utility with each statistic and with FID over the 7 DiT sets; partial Spearman controlling for log N
    (rank residualisation); bootstrap CIs (over sets) and Fisher-z CIs (df n-3 / n-4).
(c) Fixed-N pairs: gen_nN vs gen_simscenes_nN (N = 50, 100)."""
import json, math
from pathlib import Path
import numpy as np
from scipy import stats
REPO = Path("/truenas/home/arigra/permuter/ariGranevich/realness"); A = REPO / "audit"
SIM = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
DB = 1 / (119.08313902425246 - 37.59535773996415)
SETS = {"real_train": REPO / "data/rd_gate/cache/carrada_train.npz", "coherent": SIM / "coherent/rd_task/train.npz",
        **{s: SIM / f"dit_gen/{s}/rd_task/train.npz" for s in ("gen_real_scenes", "gen_n25", "gen_n50", "gen_n100", "gen_n250", "gen_simscenes_n50", "gen_simscenes_n100")}}
N_REAL = {"gen_real_scenes": 1005, "gen_n25": 25, "gen_n50": 50, "gen_n100": 100, "gen_n250": 250, "gen_simscenes_n50": 50, "gen_simscenes_n100": 100}
CL = ("pedestrian", "cyclist", "car"); rng = np.random.default_rng(0)
yy, xx = np.mgrid[-14:15, -14:15]; rr = np.hypot(yy, xx)
INNER, ANN = rr <= 2, (rr >= 8) & (rr <= 14)


def stats_obj(x, o):
    c, r1, d1, r2, d2 = map(int, o); cr, cd = int(round((r1 + r2) / 2)), int(round((d1 + d2) / 2))
    rows = np.arange(cr - 14, cr + 15); cols = np.arange(cd - 14, cd + 15) % 64
    ok = (rows >= 0) & (rows < 256)
    win = np.full((29, 29), np.nan); win[ok] = x[rows[ok]][:, cols]
    stripe = np.isin(cols, np.arange(30, 35))[None, :] & np.ones((29, 1), bool)
    pk = np.nanmax(np.where(INNER, win, np.nan)); fl = np.nanmedian(np.where(ANN & ~stripe, win, np.nan))
    pi, pj = np.unravel_index(np.nanargmax(np.where(INNER, win, -np.inf)), win.shape)
    thr = pk - 6 * DB
    def run(v, i):
        a = b = i
        while a > 0 and v[a - 1] >= thr: a -= 1
        while b < len(v) - 1 and v[b + 1] >= thr: b += 1
        return b - a + 1
    rowv = np.nan_to_num(win[pi], nan=-1); colv = np.nan_to_num(win[:, pj], nan=-1)
    return c, (pk - fl) / DB, run(colv, pi), run(rowv, pj), (pk - np.median(x)) / DB


res = {"sets": {}}
for name, p in SETS.items():
    z = np.load(p); z = {k: z[k] for k in z.files}; b = np.concatenate([[0], np.cumsum(z["n_obj"])])
    idx = np.array([i for i in range(len(z["n_obj"])) if z["n_obj"][i] > 0]); idx = rng.choice(idx, min(800, len(idx)), replace=False)
    rows = []
    for i in idx:
        x = np.asarray(z["rd"][z["sample_idx"][i]])
        for o in z["objs"][b[i]:b[i + 1]]: rows.append(stats_obj(x, o))
    rows = np.array(rows, float); out = {"objects": int(len(rows))}
    for c in range(3):
        m = rows[rows[:, 0] == c]
        if len(m): out[CL[c]] = {"n": int(len(m)), "peak_above_floor_db": float(np.median(m[:, 1])), "extent_r": float(np.median(m[:, 2])),
                                 "extent_d": float(np.median(m[:, 3])), "contrast_db": float(np.median(m[:, 4])), "pct_peak_lt3db": float((m[:, 1] < 3).mean())}
    out["all"] = {"peak_above_floor_db": float(np.median(rows[:, 1])), "contrast_db": float(np.median(rows[:, 4])), "pct_peak_lt3db": float((rows[:, 1] < 3).mean()),
                  "extent_d": float(np.median(rows[:, 3])), "extent_r": float(np.median(rows[:, 2]))}
    # class-balanced mean of per-class medians (class mix differs between sets)
    out["class_mean_peak_above_floor_db"] = float(np.mean([out[c]["peak_above_floor_db"] for c in CL if c in out]))
    res["sets"][name] = out; print(name, json.dumps(out)[:400], flush=True)

fidrows = json.loads((A / "out/a10_fid_corr.json").read_text())["rows"]
D = [s for s in N_REAL if s in fidrows]
u = np.array([fidrows[s]["truth"] for s in D]); fid = np.array([fidrows[s]["fid_i"] for s in D]); fidr = np.array([fidrows[s]["fid_r"] for s in D])
logn = np.log(np.array([N_REAL[s] for s in D], float))
feat = {"FID_inception": fid, "FID_radar": fidr, "log_N": logn,
        "peak_above_floor_db(class-mean)": np.array([res["sets"][s]["class_mean_peak_above_floor_db"] for s in D]),
        "contrast_db(all)": np.array([res["sets"][s]["all"]["contrast_db"] for s in D]),
        "pct_weak_objects(<3dB)": np.array([res["sets"][s]["all"]["pct_peak_lt3db"] for s in D]),
        "extent_d(all)": np.array([res["sets"][s]["all"]["extent_d"] for s in D])}


def rk(v): return stats.rankdata(v)


def partial(a, b, c):                 # Spearman partial of a,b given c (rank residualisation)
    ra, rb_, rc = rk(a), rk(b), rk(c)
    ea = ra - np.polyval(np.polyfit(rc, ra, 1), rc); eb = rb_ - np.polyval(np.polyfit(rc, rb_, 1), rc)
    return float(np.corrcoef(ea, eb)[0, 1])


def fisher(r, n, k=0):
    if abs(r) >= 1 or n - 3 - k <= 0: return [float("nan")] * 2
    z, se = math.atanh(r), 1 / math.sqrt(n - 3 - k); return [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)]


corr = {}
for k, v in feat.items():
    rho = float(stats.spearmanr(v, u).statistic)
    bs = []
    for _ in range(4000):
        i = rng.integers(0, len(D), len(D))
        if len(set(i)) < 4: continue
        bs.append(stats.spearmanr(v[i], u[i]).statistic)
    corr[k] = {"rho_with_utility": rho, "fisher_ci95": fisher(rho, len(D)), "boot_ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
               "rho_with_logN": float(stats.spearmanr(v, logn).statistic)}
    if k != "log_N":
        pr = partial(v, u, logn); corr[k]["partial_rho_given_logN"] = pr; corr[k]["partial_fisher_ci95"] = fisher(pr, len(D), 1)
pr = partial(fid, u, feat["peak_above_floor_db(class-mean)"]); corr["FID_inception"]["partial_rho_given_peak"] = pr
pr = partial(feat["peak_above_floor_db(class-mean)"], u, fid); corr["peak_above_floor_db(class-mean)"]["partial_rho_given_FID"] = pr
res["dit_sets"] = {s: {"N_real": N_REAL[s], "utility": float(fidrows[s]["truth"]), "utility_n_seeds": fidrows[s]["n"], "fid_i": float(fidrows[s]["fid_i"]), "fid_r": float(fidrows[s]["fid_r"]),
                       "peak_above_floor_db": res["sets"][s]["class_mean_peak_above_floor_db"]} for s in D}
res["correlations_dit_n7"] = corr
res["fixed_N_pairs"] = {f"N={n}": {s: res["dit_sets"][s] for s in (f"gen_n{n}", f"gen_simscenes_n{n}")} for n in (50, 100)}
(A / "out/a15_common_cause.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res["dit_sets"], indent=0)); print(json.dumps(corr, indent=0))
