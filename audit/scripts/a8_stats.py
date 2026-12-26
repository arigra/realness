"""AUDIT A8: independent statistics from the stored per-seed val primaries (results/*/val/*.json).
Welch t (Satterthwaite df), pooled-variance t (Student t, pooled df), exact permutation p (all C(6,3) relabelings),
Holm over the confirmatory family, contrast-of-contrasts, ladder order dependence, seed-pairing sensitivity."""
import json, glob, re, itertools, collections
from pathlib import Path
import numpy as np
from scipy import stats
R = Path("/truenas/home/arigra/permuter/ariGranevich/realness/results")
OUT = Path(__file__).resolve().parents[1] / "out"
seeds = collections.defaultdict(dict)
for f in glob.glob(str(R / "*/val/*.json")):
    j = json.load(open(f))
    if "primary" not in j: continue
    m = re.match(r"(.*)_unet_lr0\.001_e(200|20)_s(\d+)$", Path(f).stem)
    if not m:
        m2 = re.match(r"unet_lr0\.001_e200_s([123])$", Path(f).stem)          # real (gate) seeds 1-3; s0 = grid run
        if m2 and "rd_gate" in f: seeds["real"][int(m2.group(1))] = j["primary"]
        continue
    seeds[m.group(1)][int(m.group(3))] = j["primary"]
cond = {k: np.array([v[s] for s in sorted(v)]) for k, v in seeds.items()}
per = {k: {"n": len(x), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else None, "seeds": {int(s): float(seeds[k][s]) for s in sorted(seeds[k])}} for k, x in cond.items()}
multi = {k: x for k, x in cond.items() if len(x) > 1}
ss = sum(((x - x.mean()) ** 2).sum() for x in multi.values()); df = sum(len(x) - 1 for x in multi.values())
psd = float(np.sqrt(ss / df))
three = {k: x for k, x in multi.items() if len(x) == 3}
psd3 = float(np.sqrt(sum(((x - x.mean()) ** 2).sum() for x in three.values()) / sum(2 for _ in three)))
sds3 = {k: float(x.std(ddof=1)) for k, x in three.items()}
# Bartlett on 3-seed conditions (heterogeneity of seed variance)
bart = stats.bartlett(*three.values())


def contrast(a, b):
    x, y = cond[a], cond[b]
    d = float(y.mean() - x.mean())
    out = {"A": a, "B": b, "nA": len(x), "nB": len(y), "diff_B_minus_A": d}
    if len(x) > 1 and len(y) > 1:
        w = stats.ttest_ind(y, x, equal_var=False)
        se = float(np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)))
        wdf = se ** 4 / ((x.var(ddof=1) / len(x)) ** 2 / (len(x) - 1) + (y.var(ddof=1) / len(y)) ** 2 / (len(y) - 1))
        q = stats.t.ppf(0.975, wdf)
        out.update(welch_p=float(w.pvalue), welch_df=float(wdf), welch_ci95=[d - q * se, d + q * se])
        allv = np.concatenate([x, y]); n = len(x); obs = abs(d); cnt = tot = 0
        for idx in itertools.combinations(range(len(allv)), n):
            mask = np.zeros(len(allv), bool); mask[list(idx)] = True
            tot += 1; cnt += abs(allv[~mask].mean() - allv[mask].mean()) >= obs - 1e-12
        out["perm_p_exact"] = cnt / tot; out["perm_min_possible_p"] = 2 / tot
    sep = psd * np.sqrt(1 / len(x) + 1 / len(y))
    out["pooled_t_p"] = float(2 * stats.t.sf(abs(d) / sep, df)); out["pooled_z_p_as_in_repo"] = float(2 * stats.norm.sf(abs(d) / sep))
    q = stats.t.ppf(0.975, df); out["pooled_ci95"] = [d - q * sep, d + q * sep]
    out["exceeds_0.042"] = abs(d) > 0.042; out["exceeds_0.044"] = abs(d) > 0.044
    common = sorted(set(seeds[a]) & set(seeds[b]))
    if len(common) >= 3:
        pd_ = np.array([seeds[b][s] - seeds[a][s] for s in common]); out["seed_paired_t_p"] = float(stats.ttest_1samp(pd_, 0).pvalue)
    return out


CONF = [("coherent", "tuned"), ("coherent", "real_scene_simobj"), ("real_scene_simobj", "real_scene_patch_all"),
        ("real_scene_patch_all", "real_bg_patch_all"), ("real_bg_patch_all", "real"), ("real_patch_shuffled", "real_scene_patch_all"),
        ("coherent", "gen_real_scenes"), ("coherent", "eng_obj_ped"), ("coherent", "eng_objects"), ("coherent", "blobs"), ("coherent", "spec"),
        ("real_scene_simobj", "gen_real_scenes"), ("real_scene_simobj", "real_scene_patch"), ("real_scene_simobj", "real_bg_simobj"),
        ("real_bg_simobj", "real_bg_patch_all"), ("coherent", "real_scene_patch")]
res = {"per_condition": per, "pooled_sd_all_multi_seed": psd, "pooled_df": df, "pooled_sd_3seed_only": psd3, "sd_3seed": sds3,
       "bartlett_3seed": {"stat": float(bart.statistic), "p": float(bart.pvalue)}, "contrasts": [contrast(a, b) for a, b in CONF if a in cond and b in cond]}
ps = [(i, c["welch_p"]) for i, c in enumerate(res["contrasts"]) if "welch_p" in c]
m = len(ps); run = 0
for r, (i, p) in enumerate(sorted(ps, key=lambda t: t[1])):
    run = max(run, min(1, (m - r) * p)); res["contrasts"][i]["welch_p_holm"] = run
# contrast of contrasts: positions gain vs signals gain
c, s, pa = cond["coherent"], cond["real_scene_simobj"], cond["real_scene_patch_all"]
dd = (pa.mean() - s.mean()) - (s.mean() - c.mean())
se = np.sqrt(c.var(ddof=1) / 3 + 4 * s.var(ddof=1) / 3 + pa.var(ddof=1) / 3)
v = [c.var(ddof=1) / 3, 4 * s.var(ddof=1) / 3, pa.var(ddof=1) / 3]; dfw = sum(v) ** 2 / sum(x ** 2 / 2 for x in v)
res["signals_gain_minus_positions_gain"] = {"value": float(dd), "se": float(se), "df": float(dfw), "ci95": [float(dd - stats.t.ppf(.975, dfw) * se), float(dd + stats.t.ppf(.975, dfw) * se)]}
# ladder order dependence (2x2: objects sim/real-patch x background sim/real); bg_simobj is single-seed
g = lambda k: per[k]["mean"]
res["ladder_2x2"] = {"signals_effect_on_sim_bg": g("real_scene_patch_all") - g("real_scene_simobj"), "signals_effect_on_real_bg": g("real_bg_patch_all") - g("real_bg_simobj"),
                     "bg_effect_with_sim_objects": g("real_bg_simobj") - g("real_scene_simobj"), "bg_effect_with_real_patches": g("real_bg_patch_all") - g("real_scene_patch_all"),
                     "interaction": (g("real_bg_patch_all") - g("real_bg_simobj")) - (g("real_scene_patch_all") - g("real_scene_simobj")), "note": "real_bg_simobj has n=1"}
(OUT / "a8_stats.json").write_text(json.dumps(res, indent=1))
print(f"pooled SD {psd:.4f} (df {df}); 3-seed-only {psd3:.4f}; Bartlett 3-seed p={bart.pvalue:.3f}")
print("3-seed SDs:", {k: round(v, 4) for k, v in sorted(sds3.items(), key=lambda t: -t[1])})
for c in res["contrasts"]:
    print(f"{c['A']:22s}->{c['B']:22s} n{c['nA']}/{c['nB']} d={c['diff_B_minus_A']:+.3f} " + (f"Welch p={c['welch_p']:.3f} holm={c.get('welch_p_holm',float('nan')):.3f} CI[{c['welch_ci95'][0]:+.3f},{c['welch_ci95'][1]:+.3f}] perm p={c['perm_p_exact']:.2f} " if 'welch_p' in c else "") + f"pooled-t p={c['pooled_t_p']:.2g} (repo z p={c['pooled_z_p_as_in_repo']:.2g}) " + (f"paired p={c['seed_paired_t_p']:.3f}" if 'seed_paired_t_p' in c else ""))
print("signals-minus-positions:", res["signals_gain_minus_positions_gain"]); print("ladder 2x2:", res["ladder_2x2"])
