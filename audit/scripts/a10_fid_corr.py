"""AUDIT A10: FID/KID vs truth correlations, recomputed from results/rd_realism/<set>.json and the per-seed truth in
audit/out/a8_stats.json (independent of results/stats/fid_family.json). Spearman (own rank implementation with ties),
bootstrap CI over sets, leave-one-out range, seed-noise sensitivity, pairwise ranking accuracy, min-FID selection regret."""
import json, glob
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[1]; R = A.parent / "results/rd_realism"
truth = json.loads((A / "out/a8_stats.json").read_text())["per_condition"]


def rank(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v; r[m] = r[m].mean()
    return r


def spear(x, y):
    a, b = rank(x), rank(y); return float(np.corrcoef(a, b)[0, 1])


rows = {}
for f in glob.glob(str(R / "*.json")):
    s = Path(f).stem
    if s in ("summary", "vs_truth", "real_halves"): continue
    j = json.load(open(f))
    if s in truth and "fid_inception" in j:
        rows[s] = {"fid_i": j["fid_inception"], "fid_r": j["fid_radar"], "kid_i": j["kid_inception"][0], "kid_r": j["kid_radar"][0],
                   "auc": j.get("domain_classifier", {}).get("auc"), "truth": truth[s]["mean"], "n": truth[s]["n"], "seeds": list(truth[s]["seeds"].values()),
                   "n_samples": j.get("n")}
fam = lambda s: "DiT" if s.startswith("gen_") else ("tuned" if s == "tuned" or s.startswith("rev_") else ("other" if s in ("blobs", "spec") else "coherent"))
PLANNED = ["blobs", "coherent", "spec", "tuned"] + [f"{p}_{k}" for p in ("swap", "rev") for k in ("background", "labels", "scenes", "snr", "strength", "windows")]
groups = {"all": sorted(rows), "planned16": [s for s in PLANNED if s in rows], "no_generators": [s for s in rows if fam(s) != "DiT"],
          "DiT": [s for s in rows if fam(s) == "DiT"], "coherent_family": [s for s in rows if fam(s) == "coherent"], "tuned_family": [s for s in rows if fam(s) == "tuned"]}
rng = np.random.default_rng(0); out = {"n_sets": len(rows), "groups": {}}
for g, S in groups.items():
    gr = {"n": len(S)}
    for m in ("fid_i", "fid_r", "kid_i", "kid_r"):
        x = np.array([rows[s][m] for s in S]); y = np.array([rows[s]["truth"] for s in S])
        rho = spear(x, y)
        bs = [spear(x[i], y[i]) for i in (rng.integers(0, len(S), len(S)) for _ in range(2000)) if len(set(i)) > 2]
        loo = [spear(np.delete(x, k), np.delete(y, k)) for k in range(len(S))]
        # seed noise: redraw each set's truth from its seeds (n>=2: resample seeds; n=1: + N(0, 0.02))
        sn = []
        for _ in range(500):
            yy = np.array([np.mean(rng.choice(rows[s]["seeds"], len(rows[s]["seeds"]))) if rows[s]["n"] > 1 else rows[s]["truth"] + rng.normal(0, 0.02) for s in S])
            sn.append(spear(x, yy))
        pairs = [(i, k) for i in range(len(S)) for k in range(i + 1, len(S)) if y[i] != y[k] and x[i] != x[k]]
        acc = float(np.mean([(x[i] < x[k]) == (y[i] > y[k]) for i, k in pairs])) if pairs else None   # lower FID predicts higher truth
        gr[m] = {"rho": rho, "boot_ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], "loo_range": [float(min(loo)), float(max(loo))],
                 "seed_noise_ci95": [float(np.percentile(sn, 2.5)), float(np.percentile(sn, 97.5))], "pairwise_acc_lowerFID_better": acc,
                 "regret_pick_min": float(y.max() - y[np.argmin(x)]), "picked_min": S[int(np.argmin(x))], "best": S[int(np.argmax(y))]}
    out["groups"][g] = gr
    print(f"{g:16s} n={len(S):2d} " + " | ".join(f"{m} ρ={gr[m]['rho']:+.2f} CI[{gr[m]['boot_ci95'][0]:+.2f},{gr[m]['boot_ci95'][1]:+.2f}] loo[{gr[m]['loo_range'][0]:+.2f},{gr[m]['loo_range'][1]:+.2f}] pw={gr[m]['pairwise_acc_lowerFID_better']:.2f} regret={gr[m]['regret_pick_min']:.3f}" for m in ("fid_i", "fid_r")))
band = sorted([(s, r["fid_i"], r["truth"], r["n"]) for s, r in rows.items() if 188.0 <= r["fid_i"] <= 189.5], key=lambda t: t[2])
out["band_188_189.5"] = band; out["auc_values"] = sorted({round(r["auc"], 4) for r in rows.values() if r["auc"] is not None})
out["n_samples_per_set"] = sorted({r["n_samples"] for r in rows.values()}); out["rows"] = rows
print("FID 188-189.5 band:", [(s, round(f, 1), round(t, 3), n) for s, f, t, n in band])
print("domain AUC values:", out["auc_values"], "n samples:", out["n_samples_per_set"])
(A / "out/a10_fid_corr.json").write_text(json.dumps(out, indent=1))
