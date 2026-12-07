"""Footprint realism metric v1 (docs/notes/rd_metric_prereg.md): score every set from
results/rd_metric/footprints_values.npz, then Spearman against the truth score (real-val primary) next to FID, KID and
the domain classifier, over all sets and leave-one-family-out. CPU only; reads files.

    python scripts/rd_metric_v1.py    -> results/rd_metric/footprint_v1.json, results/rd_metric/footprint_v1_vs_truth.png
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr, wasserstein_distance as W1

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_footprints import CLASSES, OBJ_PROPS, PROPS, SETS  # noqa: E402

OUT = REPO / "results" / "rd_metric"
RUN = "_unet_lr0.001_e200_s{}"
FAMILIES = {"reference": lambda s: s in ("coherent", "tuned", "spec", "blobs"),
            "one-way": lambda s: s.startswith("swap_"), "reverse": lambda s: s.startswith("rev_"),
            "engine": lambda s: s.startswith("eng_")}
OTHER = {"fid_inception": lambda r: r["fid_inception"], "fid_radar": lambda r: r["fid_radar"],
         "kid_inception": lambda r: r["kid_inception"][0], "kid_radar": lambda r: r["kid_radar"][0],
         "domain_auc": lambda r: r["domain_classifier"]["auc"]}
STYLE = {"reference": ("#257de0", "o"), "one-way": ("#f47230", "s"), "reverse": ("#00b894", "^"),
         "engine": ("#f2a600", "D")}                    # reference palette slots 1-4 + a shape per family


def family(s):
    return next(f for f, sel in FAMILIES.items() if sel(s))


def truth(s, seed):
    for d in ("rd_truth", "rd_swap"):
        p = REPO / "results" / d / "val" / f"{s}{RUN.format(seed)}.json"
        if p.exists():
            return json.loads(p.read_text())["primary"]
    return None


def footprint_v1(v, name):
    d = {}
    for c in CLASSES:
        d[c] = {}
        for p in PROPS:
            x = v[f"{name}|{c}|{p}"]
            if p in OBJ_PROPS and not len(x):
                continue                                # empty class: objects-per-frame only (flagged)
            d[c][p] = W1(x, v[f"real|{c}|{p}"]) / W1(v[f"real_half_A|{c}|{p}"], v[f"real_half_B|{c}|{p}"])
    per_class = {c: float(np.mean(list(dc.values()))) for c, dc in d.items()}
    return {"footprint_v1": float(np.mean(list(per_class.values()))), "per_class": per_class,
            "per_property": {p: float(np.mean([d[c][p] for c in CLASSES if p in d[c]])) for p in PROPS},
            "components": d, "empty_class": [c for c in CLASSES if len(d[c]) < len(PROPS)]}


def rho(x, y):
    r = spearmanr(x, y)
    return {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 4), "n": len(x)}


def correlations(rows, scores, tkey):
    out = {}
    groups = {"all": lambda s: True, **{f"without {f}": (lambda f: lambda s: family(s) != f)(f) for f in FAMILIES}}
    for g, sel in groups.items():
        ss = [s for s in rows if sel(s)]
        out[g] = {k: rho([rows[s][k] for s in ss], [rows[s][tkey] for s in ss]) for k in scores}
    return out


def main():
    v = dict(np.load(OUT / "footprints_values.npz"))
    fp = {s: footprint_v1(v, s) for s in SETS + ["real_half_B"]}
    rows = {}
    for s in SETS:
        t1 = truth(s, 1)
        if t1 is None:
            continue
        seeds = [t for t in (truth(s, k) for k in (1, 2, 3)) if t is not None]
        r = {"family": family(s), "truth_s1": t1, "truth_mean": float(np.mean(seeds)), "truth_seeds": len(seeds),
             "footprint_v1": fp[s]["footprint_v1"], **{f"fp_{c}": fp[s]["per_class"][c] for c in CLASSES},
             **{f"fp_{p}": fp[s]["per_property"][p] for p in PROPS}}
        rp = REPO / "results" / "rd_realism" / f"{s}.json"
        if rp.exists():
            real = json.loads(rp.read_text())
            r.update({k: f(real) for k, f in OTHER.items()})
        rows[s] = r
    fp_scores = ["footprint_v1"] + [f"fp_{c}" for c in CLASSES] + [f"fp_{p}" for p in PROPS]
    common = {s: r for s, r in rows.items() if all(k in r for k in OTHER)}
    out = {"floor_real_half_B": fp["real_half_B"], "sets": rows, "footprint_components": fp,
           "spearman": {}}
    for tkey in ("truth_s1", "truth_mean"):
        out["spearman"][tkey] = {
            f"common sets (n={len(common)})": correlations(common, ["footprint_v1", *OTHER], tkey),
            f"all sets with truth (n={len(rows)})": correlations(rows, fp_scores, tkey)}
    (OUT / "footprint_v1.json").write_text(json.dumps(out, indent=1))

    print(f"floor (real half B vs real): {fp['real_half_B']['footprint_v1']:.2f}")
    print(f"{'set':20s} {'family':9s} truth_s1 footprint  ped    cyc    car    " + " ".join(f"{k:>9s}" for k in OTHER))
    for s, r in sorted(rows.items(), key=lambda kv: -kv[1]["truth_s1"]):
        print(f"{s:20s} {r['family']:9s} {r['truth_s1']:.4f}   {r['footprint_v1']:7.2f}  "
              f"{r['fp_pedestrian']:5.2f}  {r['fp_cyclist']:5.2f}  {r['fp_car']:5.2f}  "
              + " ".join(f"{r[k]:9.4f}" if k in r else f"{'-':>9s}" for k in OTHER))
    for tkey, blocks in out["spearman"].items():
        for name, block in blocks.items():
            print(f"\nSpearman rho (p) vs {tkey}, {name}")
            for g, d in block.items():
                print(f"  {g:18s} n={next(iter(d.values()))['n']:2d}  "
                      + "  ".join(f"{k} {x['rho']:+.2f} ({x['p']:.3f})" for k, x in d.items()))

    # scatter: truth (seed 1) against each score, one panel per score, colour + shape by family
    panels = ["footprint_v1", *OTHER]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6), sharey=True)
    for ax, k in zip(axs.flat, panels):
        ss = [s for s in rows if k in rows[s]]
        for f, (col, mk) in STYLE.items():
            fs = [s for s in ss if rows[s]["family"] == f]
            ax.scatter([rows[s][k] for s in fs], [rows[s]["truth_s1"] for s in fs], s=46, c=col, marker=mk,
                       edgecolors="white", linewidths=1.0, label=f, zorder=3)
        r = rho([rows[s][k] for s in ss], [rows[s]["truth_s1"] for s in ss])
        ax.set_title(f"{k}   rho {r['rho']:+.2f} (p {r['p']:.2f}, n {r['n']})", fontsize=10, color="#191919")
        ax.set_xlabel(k + ("  (higher = less real)" if k != "domain_auc" else "  (1.0 for every set)"),
                      fontsize=9, color="#666666")
        ax.grid(color="#e6e6e6", linewidth=0.6, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if k == "footprint_v1":
            for s in ss:                               # selective labels: the extremes of truth
                if rows[s]["truth_s1"] in sorted(rows[x]["truth_s1"] for x in ss)[:2] + \
                        sorted(rows[x]["truth_s1"] for x in ss)[-2:]:
                    ax.annotate(s, (rows[s][k], rows[s]["truth_s1"]), fontsize=7, color="#666666",
                                xytext=(4, 3), textcoords="offset points")
    for ax in axs[:, 0]:
        ax.set_ylabel("truth: real-val primary (seed 1)", fontsize=9, color="#666666")
    axs.flat[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Realism scores vs truth across synthetic CARRADA sets (realism: higher = less real)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "footprint_v1_vs_truth.png", dpi=130)


if __name__ == "__main__":
    main()
