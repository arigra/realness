"""Reviewer item 3: does realism (FID) rank training value (truth score) WITHIN a family of related sets, and pooled?
CPU only; reads results/rd_realism/<set>.json and every truth run (scripts/journal_pack.collect).

Truth = mean over the seeds present (n listed). FID grows with the gap, so "realism predicts truth" = NEGATIVE rho.
Sets that share a parent (e.g. every coherent variant renders with coherent's engine) are not independent samples;
p-values are descriptive only.

    python scripts/rd_fid_family.py   -> results/stats/fid_family.json, docs/notes/fid_analysis.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.journal_pack import Runs, collect  # noqa: E402

PLANNED = ["coherent", "tuned", "spec", "blobs", *(f"swap_{s}" for s in ("scenes", "strength", "background", "snr",
                                                                         "windows", "labels")),
           *(f"rev_{s}" for s in ("scenes", "strength", "background", "snr", "windows", "labels"))]
LEAD8 = ("coherent", "eng_objects", "eng_obj_ped", "eng_obj_cyc", "eng_obj_car", "eng_temporal", "swap_scenes",
         "swap_labels")      # the draft's 8 (Figure 2 of 2026-12-25): coherent variants with FID 188.3-189.1
FAMILY = {
    "coherent renderer": lambda s: s == "coherent" or s.startswith(("swap_", "eng_", "recipe_", "transplant_"))
    or s in ("car_fixed", "cyc_fixed", "real_car_patch", "real_cyc_patch", "real_scene_patch", "real_scene_simobj",
             "real_scene_patch_all"),
    "tuned renderer": lambda s: s == "tuned" or s.startswith("rev_"),
    "DiT generator": lambda s: s.startswith(("gen_",)),
    "other": lambda s: s in ("spec", "blobs", "real_bg_simobj"),
}
PARENT = {"swap_": "coherent + one tuned piece", "rev_": "tuned + one coherent piece", "eng_": "coherent engine piece",
          "recipe_": "coherent, scene sampler changed", "transplant_": "coherent background + real-N tracks",
          "gen_n": "DiT fine-tuned on N windows", "gen_simscenes": "DiT(N) on coherent scenes",
          "gen_real_scenes": "DiT fine-tuned on all train", "real_": "coherent scenes/objects + real pieces",
          "car_fixed": "coherent, car model changed", "cyc_fixed": "coherent, cyclist model changed"}


def family(s):
    return next(f for f, test in FAMILY.items() if test(s))


def parent(s):
    return next((v for k, v in PARENT.items() if s.startswith(k)), s)


def rho(rows, key):
    x = [r[key] for r in rows]
    y = [r["truth"] for r in rows]
    if len(rows) < 4:
        return None
    r, p = spearmanr(x, y)
    return {"rho": float(r), "p_descriptive": float(p), "n": len(rows)}


def main():
    runs = Runs(collect())
    rows = []
    for f in sorted((REPO / "results/rd_realism").glob("*.json")):
        if f.stem in ("summary", "vs_truth", "real_halves"):
            continue
        r = json.loads(f.read_text())
        seeds = runs.seeds(f.stem)
        if not seeds:
            continue
        rows.append({"set": f.stem, "family": family(f.stem), "parent": parent(f.stem),
                     "fid_inception": r["fid_inception"], "fid_radar": r["fid_radar"],
                     "domain_auc": r["domain_classifier"]["auc"], "truth": float(np.mean(list(seeds.values()))),
                     "truth_seeds": seeds, "planned": f.stem in PLANNED})
    band = sorted([r for r in rows if r["set"] in LEAD8], key=lambda r: r["truth"])
    extra = sorted([r["set"] for r in rows if r["family"] == "coherent renderer" and r["set"] not in LEAD8
                    and 188.3 <= r["fid_inception"] <= 189.1])
    out = {"lead_coherent_band": {"sets": [r["set"] for r in band],
                                  "fid_range": [min(r["fid_inception"] for r in band), max(r["fid_inception"] for r in band)],
                                  "truth_range": [band[0]["truth"], band[-1]["truth"]], "n": len(band),
                                  "also_in_band_now": extra},
           "pooled": {k: rho(rows, k) for k in ("fid_inception", "fid_radar")},
           "planned16": {k: rho([r for r in rows if r["planned"]], k) for k in ("fid_inception", "fid_radar")},
           "within_family": {f: {k: rho([r for r in rows if r["family"] == f], k) for k in ("fid_inception", "fid_radar")}
                             for f in FAMILY},
           "rows": rows}
    out["n_planned"] = sum(r["planned"] for r in rows)
    out["n_expanded_23"] = "the 23 sets of the first Figure 2 (2026-12-25): sets with a truth score and an FID then"
    (REPO / "results/stats").mkdir(parents=True, exist_ok=True)
    (REPO / "results/stats/fid_family.json").write_text(json.dumps(out, indent=1))
    write_md(out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def fr(x):
    return "–" if x is None else f"ρ = {x['rho']:+.2f} (n = {x['n']}, p = {x['p_descriptive']:.2g})"


def write_md(o):
    b = o["lead_coherent_band"]
    rows = sorted(o["rows"], key=lambda r: (r["family"], r["fid_inception"]))
    L = ["# FID vs training value, within families (generated by scripts/rd_fid_family.py)", "",
         "## Lead result: near-identical FID, very different training value", "",
         f"{b['n']} variants of the coherent renderer have Inception FID {b['fid_range'][0]:.1f}–{b['fid_range'][1]:.1f} "
         f"(a 0.8-point spread) but truth scores {b['truth_range'][0]:.3f}–"
         f"{b['truth_range'][1]:.3f}: " + ", ".join(f"{r['set']} {r['truth']:.3f} (FID {r['fid_inception']:.1f}, "
                                                   f"n={len(r['truth_seeds'])})"
                                                   for r in sorted([x for x in o['rows'] if x['set'] in b['sets']],
                                                                   key=lambda r: r['truth'])) + ".",
         "FID cannot separate them, while the detector trained on them differs by far more than the seed noise "
         "(pooled seed SD 0.0195). The draft quoted truth 0.073–0.188 from the seeds then present; with all seeds "
         "now the range is as above. Scored since, also in the same FID band: " + ", ".join(
             f"{r['set']} {r['truth']:.3f}" for r in o['rows'] if r['set'] in b['also_in_band_now']) + ".", "",
         "## Rank correlations (negative = lower FID goes with higher truth)", "",
         "| scope | Inception FID | radar-feature FID | status |", "|---|---|---|---|",
         f"| planned 16 sets (rd_realism.py's list, 2026-12-04: coherent, tuned, spec, blobs, 6 swaps, 6 reverse "
         f"swaps; {o['n_planned']} have truth scores) | {fr(o['planned16']['fid_inception'])} | "
         f"{fr(o['planned16']['fid_radar'])} | confirmatory |",
         f"| all {len(o['rows'])} sets with FID and truth now (expanded: + engine, recipe, step 5–8, DiT, transplant) | "
         f"{fr(o['pooled']['fid_inception'])} | {fr(o['pooled']['fid_radar'])} | exploratory |"]
    for f, v in o["within_family"].items():
        L.append(f"| within family: {f} | {fr(v['fid_inception'])} | {fr(v['fid_radar'])} | exploratory |")
    L += ["", "The first Figure 2 (2026-12-25) used 23 sets (those with an FID at the time); the planned analysis was "
          "the 16 sets above. The expanded sets were added after the plan, so their correlations are exploratory.", "",
          "**Caution:** members of a family share a parent (every coherent-renderer set reuses coherent's engine, "
          "seeds and scenes; every swap and reverse swap differs from its parent by one piece), so they are not "
          "independent samples and the p-values are descriptive. Confirmatory contrasts are the pre-registered ones "
          "(uncertainty.md); the six swaps were a screening step (exploratory).", "",
          "## All sets", "", "| family | set | parent | Inception FID | radar FID | domain AUC | truth (n) |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['family']} | {r['set']}{' *' if r['planned'] else ''} | {r['parent']} | {r['fid_inception']:.1f} | "
                 f"{r['fid_radar']:.3f} | {r['domain_auc']:.3f} | {r['truth']:.3f} ({len(r['truth_seeds'])}) |")
    L += ["", "\\* = one of the 16 planned sets.", ""]
    (REPO / "docs/notes/fid_analysis.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
