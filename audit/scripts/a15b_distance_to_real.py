"""AUDIT A15b (POST HOC, exploratory; chosen after seeing A15): object-signal DISTANCE to real (class-mean |peak-above-floor
gen - real_train| in dB) instead of strength, vs utility over the 7 DiT sets; Spearman, partial given log N, bootstrap CI."""
import json, math
from pathlib import Path
import numpy as np
from scipy import stats
A = Path("/truenas/home/arigra/permuter/ariGranevich/realness/audit"); r = json.loads((A / "out/a15_common_cause.json").read_text())
S, D = r["sets"], r["dit_sets"]; CL = ("pedestrian", "cyclist", "car"); names = list(D)
dist = np.array([np.mean([abs(S[s][c]["peak_above_floor_db"] - S["real_train"][c]["peak_above_floor_db"]) for c in CL]) for s in names])
u = np.array([D[s]["utility"] for s in names]); ln = np.log([D[s]["N_real"] for s in names]); fid = np.array([D[s]["fid_i"] for s in names])
rk = stats.rankdata
def partial(a, b, c):
    ra, rb, rc = rk(a), rk(b), rk(c); ea = ra - np.polyval(np.polyfit(rc, ra, 1), rc); eb = rb - np.polyval(np.polyfit(rc, rb, 1), rc)
    return float(np.corrcoef(ea, eb)[0, 1])
def fisher(x, n, k=0):
    z, se = math.atanh(x), 1 / math.sqrt(n - 3 - k); return [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)]
rng = np.random.default_rng(0); bs = []
for _ in range(4000):
    i = rng.integers(0, 7, 7)
    if len(set(i)) >= 4 and len(set(dist[i])) > 1 and len(set(u[i])) > 1: bs.append(stats.spearmanr(dist[i], u[i]).statistic)
rho = float(stats.spearmanr(dist, u).statistic); pr = partial(dist, u, ln)
out = {"dist_db": dict(zip(names, dist.round(2).tolist())), "rho_dist_utility": rho, "fisher_ci95": fisher(rho, 7), "boot_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
       "rho_dist_logN": float(stats.spearmanr(dist, ln).statistic), "partial_given_logN": pr, "partial_fisher_ci95": fisher(pr, 7, 1),
       "rho_dist_fid": float(stats.spearmanr(dist, fid).statistic), "partial_fid_given_dist": partial(fid, u, dist), "partial_dist_given_fid": partial(dist, u, fid)}
print(json.dumps(out, indent=1)); (A / "out/a15b_distance_to_real.json").write_text(json.dumps(out, indent=1))
