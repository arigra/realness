"""AUDIT A8b: Holm fix for a8_stats.py (new file; a8_stats.py is left as it was).
Bug in a8_stats.py: Holm's m was the number of TESTABLE contrasts (12 of the 16 in CONF: the four involving the
single-seed real_scene_patch and real_bg_simobj were left out), while the report said "Holm (16)". Here every member of
the 16-contrast family counts; an untestable member (an arm with < 2 seeds) enters with p = 1.

Two inputs: (old) the per-seed primaries exactly as the old run used them (out/a8_stats.json "per_condition"), so
the old numbers can be compared one to one; (current) results/*/val/*.json now (e.g. real_bg_simobj s3 has arrived).
-> out/a8b_stats_holm16.json
"""
import collections
import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

R = Path("/truenas/home/arigra/permuter/ariGranevich/realness/results")
OUT = Path(__file__).resolve().parents[1] / "out"
CONF = [("coherent", "tuned"), ("coherent", "real_scene_simobj"), ("real_scene_simobj", "real_scene_patch_all"),
        ("real_scene_patch_all", "real_bg_patch_all"), ("real_bg_patch_all", "real"), ("real_patch_shuffled", "real_scene_patch_all"),
        ("coherent", "gen_real_scenes"), ("coherent", "eng_obj_ped"), ("coherent", "eng_objects"), ("coherent", "blobs"), ("coherent", "spec"),
        ("real_scene_simobj", "gen_real_scenes"), ("real_scene_simobj", "real_scene_patch"), ("real_scene_simobj", "real_bg_simobj"),
        ("real_bg_simobj", "real_bg_patch_all"), ("coherent", "real_scene_patch")]


def current_seeds():
    seeds = collections.defaultdict(dict)
    for f in glob.glob(str(R / "*/val/*.json")):
        j = json.load(open(f))
        if "primary" not in j:
            continue
        m = re.match(r"(.*)_unet_lr0\.001_e(200|20)_s(\d+)$", Path(f).stem)
        if not m:
            m2 = re.match(r"unet_lr0\.001_e200_s([123])$", Path(f).stem)
            if m2 and "rd_gate" in f:
                seeds["real"][int(m2.group(1))] = j["primary"]
            continue
        seeds[m.group(1)][int(m.group(3))] = j["primary"]
    return seeds


def welch(x, y):
    d = float(y.mean() - x.mean())
    if len(x) < 2 or len(y) < 2:
        return {"diff": d, "nA": len(x), "nB": len(y), "testable": False, "welch_p": 1.0}
    va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))
    p = float(2 * stats.t.sf(abs(d) / se, df))
    q = stats.t.ppf(0.975, df)
    return {"diff": d, "nA": len(x), "nB": len(y), "testable": True, "welch_p": p, "welch_df": float(df),
            "welch_ci95": [float(d - q * se), float(d + q * se)]}


def holm(ps):
    """Holm step-down over ALL members (untestable ones already carry p = 1)."""
    m, order, adj, run = len(ps), np.argsort(ps, kind="stable"), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def family(seeds, label):
    cond = {k: np.array([v[s] for s in sorted(v)]) for k, v in seeds.items()}
    rows = [{"A": a, "B": b, **welch(cond[a], cond[b])} for a, b in CONF]
    adj = holm(np.array([r["welch_p"] for r in rows]))
    adj12 = {}
    t = [i for i, r in enumerate(rows) if r["testable"]]
    a12 = holm(np.array([rows[i]["welch_p"] for i in t]))
    for k, i in enumerate(t):
        adj12[i] = float(a12[k])
    for i, r in enumerate(rows):
        r["holm_m16"] = float(adj[i])
        r["holm_testable_only"] = adj12.get(i)
    print(f"\n[{label}] m = {len(rows)} (testable {len(t)})")
    for r in rows:
        print(f"  {r['A']:22s} -> {r['B']:22s} n{r['nA']}/{r['nB']} d={r['diff']:+.3f} p={r['welch_p']:.4f} "
              f"Holm16={r['holm_m16']:.4f} Holm(testable only)={r['holm_testable_only'] if r['holm_testable_only'] is None else round(r['holm_testable_only'], 4)}")
    return {"m": len(rows), "testable": len(t), "seeds": {k: {int(s): float(v) for s, v in d.items()} for k, d in seeds.items()},
            "contrasts": rows}


old = json.loads((OUT / "a8_stats.json").read_text())["per_condition"]
old_seeds = {k: {int(s): v for s, v in d["seeds"].items()} for k, d in old.items()}
res = {"old_inputs": family(old_seeds, "old inputs (as a8_stats.py ran)"), "current_inputs": family(current_seeds(), "current results")}
for lab in ("old_inputs", "current_inputs"):
    ped = [r for r in res[lab]["contrasts"] if r["B"] == "eng_obj_ped"][0]
    res[f"{lab}_eng_obj_ped"] = {k: ped[k] for k in ("diff", "welch_p", "holm_m16", "holm_testable_only")}
    print(lab, "coherent -> eng_obj_ped:", res[f"{lab}_eng_obj_ped"])
(OUT / "a8b_stats_holm16.json").write_text(json.dumps(res, indent=1))
