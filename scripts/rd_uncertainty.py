"""Seed uncertainty of the truth score, from every run present (scripts/journal_pack.collect: all val JSONs).

  - the PRE-REGISTERED band: 0.042 = 2 x SD of coherent seeds 1-3 (rd_engine_prereg.md, fixed 2026-12-04), for a single
    run vs the coherent mean; and the LATER pooled rule (from 2026-12-23): 0.044 for two 3-seed means (pooled seed SD
    0.025 at the time). Kept apart; both recomputed here with all runs now present.
  - per-condition seed SD (n >= 2) and the pooled SD (variances pooled by degrees of freedom)
  - paired differences where two conditions share the seed (and, for fine-tune arms, the real-N subset)
  - Welch (unequal-variance) tests for the planned contrasts, next to the equal-variance (pooled) version

    python scripts/rd_uncertainty.py   -> results/stats/uncertainty.json, docs/notes/uncertainty.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.journal_pack import Runs, collect  # noqa: E402

OUT = REPO / "results/stats"
# planned contrasts (B minus A) and where they come from
CONTRASTS = [
    ("coherent", "tuned", "Fig 1: tuned looks better, trains worse", "confirmatory"),
    ("coherent", "gen_real_scenes", "DiT data vs coherent", "confirmatory"),
    ("coherent", "real_scene_simobj", "ladder: real scenes", "confirmatory"),
    ("real_scene_simobj", "real_scene_patch_all", "ladder: real patches", "confirmatory"),
    ("real_scene_patch_all", "real_bg_patch_all", "ladder: real background (journal d)", "confirmatory"),
    ("real_bg_patch_all", "real", "ladder: rest of the gap", "confirmatory"),
    ("real_scene_patch_all", "real_patch_shuffled", "patch position shuffle (journal d)", "confirmatory"),
    ("coherent", "real_bg_simobj", "real background alone", "confirmatory"),
    ("coherent", "eng_objects", "engine: objects", "confirmatory"),
    ("coherent", "eng_obj_ped", "engine: pedestrian objects", "confirmatory"),
    ("coherent", "eng_obj_cyc", "engine: cyclist objects", "confirmatory"),
    ("coherent", "eng_obj_car", "engine: car objects", "confirmatory"),
    ("coherent", "blobs", "no physics", "confirmatory"),
    ("coherent", "spec", "older spec simulator", "confirmatory"),
    *[("coherent", f"swap_{s}", f"swap {s}", "exploratory")
      for s in ("scenes", "strength", "background", "snr", "windows", "labels")],
    *[(f"ft_a_n{n}", f"ft_{arm}_n{n}", f"curve N={n}: {arm} vs a", "confirmatory")
      for n in (25, 50, 100, 250) for arm in ("b", "c", "d", "e")],
    *[("ft_b_n25", f"ft_{r}_n25", f"recipe {r} vs b", "confirmatory") for r in ("R1", "R2", "R3", "R4")],
]


def welch(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = y.mean() - x.mean()
    if len(x) < 2 or len(y) < 2:
        return {"diff": float(d), "n": [len(x), len(y)]}
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)) if se > 0 else np.inf
    t = d / se if se > 0 else np.inf
    p = float(2 * stats.t.sf(abs(t), df)) if np.isfinite(t) else 0.0
    half = float(stats.t.ppf(0.975, df) * se) if np.isfinite(df) else 0.0
    return {"diff": float(d), "n": [len(x), len(y)], "welch_se": float(se), "welch_df": float(df),
            "welch_p": p, "welch_ci95": [float(d - half), float(d + half)]}


def main():
    runs = Runs(collect())
    conds = {s: runs.seeds(s) for s in runs.by if runs.seeds(s)}
    sd = {s: float(np.std(list(v.values()), ddof=1)) for s, v in conds.items() if len(v) >= 2}
    dfs = {s: len(conds[s]) - 1 for s in sd}
    pooled = float(np.sqrt(sum(dfs[s] * sd[s] ** 2 for s in sd) / sum(dfs.values())))
    big = {s: v for s, v in sd.items() if len(conds[s]) >= 3}
    pooled3 = float(np.sqrt(np.mean([v ** 2 for v in big.values()]))) if big else float("nan")
    coh = list(conds["coherent"].values())
    rules = {
        "prereg_0.042": {"definition": "2 x SD of coherent seeds 1-3 (single run vs coherent mean; rd_engine_prereg.md)",
                         "value_then": 0.042, "coherent_seeds": coh,
                         "value_now": float(2 * np.std(coh, ddof=1))},
        "pooled_0.044": {"definition": "smallest trustworthy difference of two 3-seed means, from the pooled seed SD "
                                       "(EXPERIMENT_INDEX.md, from 2026-12-23; pooled SD 0.025 then)",
                         "value_then": 0.044, "pooled_sd_now": pooled, "pooled_sd_now_3seed_conditions": pooled3,
                         "two_se_of_diff_3v3_now": float(2 * pooled * np.sqrt(2 / 3)),
                         "t_crit_ci95_halfwidth_3v3_now": float(stats.t.ppf(0.975, sum(dfs.values()))
                                                                * pooled * np.sqrt(2 / 3))},
    }
    # paired differences: same seed (and same subset for ft arms at the same N)
    paired = {}
    for a, b, what, kind in CONTRASTS:
        if a in conds and b in conds:
            common = sorted(set(conds[a]) & set(conds[b]))
            if len(common) >= 2:
                d = np.array([conds[b][k] - conds[a][k] for k in common])
                paired[f"{b} - {a}"] = {"seeds": common, "diffs": d.tolist(), "mean": float(d.mean()),
                                         "sd": float(d.std(ddof=1)),
                                         "p_paired_t": float(stats.ttest_rel([conds[b][k] for k in common],
                                                                             [conds[a][k] for k in common]).pvalue)}
    tests = []
    for a, b, what, kind in CONTRASTS:
        if a not in conds or b not in conds:
            continue
        r = welch(list(conds[a].values()), list(conds[b].values()))
        x, y = list(conds[a].values()), list(conds[b].values())
        if len(x) >= 2 and len(y) >= 2:
            se_eq = pooled * np.sqrt(1 / len(x) + 1 / len(y))
            r["pooled_se"] = float(se_eq)
            r["pooled_p"] = float(2 * stats.norm.sf(abs(r["diff"]) / se_eq))
        r.update({"A": a, "B": b, "what": what, "kind": kind, "mean_A": float(np.mean(x)), "mean_B": float(np.mean(y)),
                  "exceeds_0.042": abs(r["diff"]) > 0.042, "exceeds_0.044": abs(r["diff"]) > 0.044})
        tests.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"rules": rules, "per_condition": {s: {"seeds": conds[s], "mean": float(np.mean(list(conds[s].values()))),
                                                 "sd": sd.get(s)} for s in sorted(conds)},
           "pooled_sd": pooled, "pooled_df": int(sum(dfs.values())), "paired": paired, "contrasts": tests}
    (OUT / "uncertainty.json").write_text(json.dumps(res, indent=1))
    write_md(res)
    print(json.dumps(rules, indent=1))


def f(x, k=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{k}f}"


def write_md(res):
    r = res["rules"]
    L = ["# Seed uncertainty of the truth score (generated by scripts/rd_uncertainty.py)", "",
         "Two rules, kept apart:", "",
         f"- **Pre-registered band 0.042** (rd_engine_prereg.md, 2026-12-04): 2 × SD of coherent seeds 1–3 "
         f"({', '.join(f'{v:.4f}' for v in r['prereg_0.042']['coherent_seeds'])}), used for a single run vs the "
         f"coherent mean. Recomputed now: {f(r['prereg_0.042']['value_now'], 4)} (same three seeds). This band is "
         "kept as the confirmatory rule for the runs pre-registered with it.",
         f"- **Later pooled rule 0.044** (EXPERIMENT_INDEX.md, from 2026-12-23; pooled seed SD 0.025 then): the "
         f"smallest trustworthy difference between two 3-seed means. Recomputed now from {res['pooled_df']} degrees of "
         f"freedom: pooled SD **{f(res['pooled_sd'], 4)}**; 2·SE of a 3-vs-3 difference = "
         f"{f(r['pooled_0.044']['two_se_of_diff_3v3_now'], 4)}; t-based 95% half-width = "
         f"{f(r['pooled_0.044']['t_crit_ci95_halfwidth_3v3_now'], 4)}. Labelled as a later, post-hoc rule.",
         "", "Seed SD is not homogeneous (e.g. real_scene_patch_all), so every planned contrast is also given with "
         "Welch's unequal-variance test; with 3 seeds per side Welch has few degrees of freedom and is conservative.",
         "", "## Per condition (seeds, mean, SD)", "", "| condition | n | seeds | mean | SD |", "|---|---|---|---|---|"]
    for s, v in res["per_condition"].items():
        L.append(f"| {s} | {len(v['seeds'])} | {', '.join(f'{x:.3f}' for x in v['seeds'].values())} | "
                 f"{f(v['mean'])} | {f(v['sd'])} |")
    L += ["", "## Planned contrasts (B − A)", "",
          "| kind | contrast | n A/B | mean A | mean B | B − A | > 0.042 | > 0.044 | pooled p | Welch 95% CI | Welch p |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in res["contrasts"]:
        ci = t.get("welch_ci95")
        L.append(f"| {t['kind']} | {t['what']}: {t['B']} − {t['A']} | {t['n'][0]}/{t['n'][1]} | {f(t['mean_A'])} | "
                 f"{f(t['mean_B'])} | **{t['diff']:+.3f}** | {'yes' if t['exceeds_0.042'] else 'no'} | "
                 f"{'yes' if t['exceeds_0.044'] else 'no'} | {f(t.get('pooled_p'))} | "
                 f"{'[' + f(ci[0]) + ', ' + f(ci[1]) + ']' if ci else '–'} | {f(t.get('welch_p'))} |")
    L += ["", "## Paired differences (same seed; fine-tune arms also share the real-N subset)", "",
          "| contrast | seeds | per-seed differences | mean | SD | paired-t p |", "|---|---|---|---|---|---|"]
    for k, v in res["paired"].items():
        L.append(f"| {k} | {v['seeds']} | {', '.join(f'{d:+.3f}' for d in v['diffs'])} | {v['mean']:+.3f} | "
                 f"{f(v['sd'])} | {f(v['p_paired_t'])} |")
    L += ["", "Exploratory rows (the six swaps) are screening contrasts; they are not part of the confirmatory set "
          "and are not corrected for multiplicity. Conditions with one seed get no test (n = 1).", ""]
    (REPO / "docs/notes/uncertainty.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
