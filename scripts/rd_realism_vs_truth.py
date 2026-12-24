"""Realism scores (results/rd_realism/<set>.json) against the truth score (real CARRADA val primary of the detector
trained on the set; results/rd_truth/val, results/rd_swap/val), across all synthetic sets. CPU only; reads JSONs.

Spearman rho (and its two-sided p) for every realism score, over all sets and within the two swap families
(one-way swaps + coherent; reverse swaps + tuned). Truth = seed 1, and a variant with the coherent / tuned
3-seed means. FID, KID and the earlier score all grow with the synthetic-real gap, so "realism predicts truth" means a NEGATIVE rho.

The domain classifier is left out: its AUC is 1.0 (to float precision) for every synthetic set, so it does not rank.

    python scripts/rd_realism_vs_truth.py      -> results/rd_realism/vs_truth.json (+ printed tables)
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
RUN = "_unet_lr0.001_e200_s{}"
SCORES = {"fid_inception": lambda r: r["fid_inception"], "fid_radar": lambda r: r["fid_radar"],
          "kid_inception": lambda r: r["kid_inception"][0], "kid_radar": lambda r: r["kid_radar"][0],
          "earlier_score": lambda r: r["earlier_realism"]["score_sum"]}
FAMILIES = {"one-way + coherent": lambda s: s == "coherent" or s.startswith("swap_"),
            "reverse + tuned": lambda s: s == "tuned" or s.startswith("rev_")}


def truth(s, seed):
    for d in ("rd_truth", "rd_swap"):
        p = REPO / "results" / d / "val" / f"{s}{RUN.format(seed)}.json"
        if p.exists():
            return json.loads(p.read_text())["primary"]
    return None


def rho(x, y):
    r = spearmanr(x, y)
    return {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 4), "n": len(x)}


def main():
    sets = sorted(p.stem for p in (REPO / "results/rd_realism").glob("*.json")
                  if p.stem not in ("summary", "real_halves", "vs_truth"))
    real = {s: json.loads((REPO / f"results/rd_realism/{s}.json").read_text()) for s in sets}
    t1 = {s: truth(s, 1) for s in sets}
    tm = {s: float(np.mean([truth(s, k) for k in (1, 2, 3)])) if s in ("coherent", "tuned") else t1[s] for s in sets}
    sets = [s for s in sets if t1[s] is not None]
    out = {"sets": {s: {"truth_s1": t1[s], "truth_mean": tm[s], **{k: f(real[s]) for k, f in SCORES.items()}}
                    for s in sets}, "spearman": {}}
    for tname, t in (("truth_s1", t1), ("truth_coherent_tuned_3seed_mean", tm)):
        out["spearman"][tname] = {"all": {k: rho([f(real[s]) for s in sets], [t[s] for s in sets])
                                          for k, f in SCORES.items()}}
        for fam, sel in FAMILIES.items():
            ss = [s for s in sets if sel(s)]
            out["spearman"][tname][fam] = {k: rho([f(real[s]) for s in ss], [t[s] for s in ss])
                                          for k, f in SCORES.items()}
    (REPO / "results/rd_realism/vs_truth.json").write_text(json.dumps(out, indent=1))
    print(f"{'set':18s} truth_s1 " + " ".join(f"{k:>13s}" for k in SCORES))
    for s in sorted(sets, key=lambda s: -t1[s]):
        print(f"{s:18s} {t1[s]:.4f}   " + " ".join(f"{SCORES[k](real[s]):13.4f}" for k in SCORES))
    for tname, block in out["spearman"].items():
        print(f"\nSpearman rho (p) vs {tname}")
        for grp, d in block.items():
            print(f"  {grp:20s} n={next(iter(d.values()))['n']:2d}  " +
                  "  ".join(f"{k} {v['rho']:+.2f} ({v['p']:.3f})" for k, v in d.items()))


if __name__ == "__main__":
    main()
