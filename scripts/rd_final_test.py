"""Frozen final test (docs/notes/journal_batch2_prereg.md, part E). The test split is scored ONCE, after every seed of
the plan has finished, for exactly the checkpoints listed in results/final_test/plan.json (frozen by the prereg
commit), with the primary contrasts and thresholds fixed there. Earlier test use, disclosed: the gate scored test
once on 2026-12-02 (U-Net seeds 1-2 and TMVA-Net; commit 205bc10), as rd_gate_prereg.md prescribed.

    python scripts/rd_final_test.py plan      # writes results/final_test/plan.json (done once, at the prereg)
    python scripts/rd_final_test.py status    # which planned checkpoints exist (no test data loaded)
    python scripts/rd_final_test.py score --i-have-checked-all-seeds-are-done   # ONCE; refuses if anything is missing
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = REPO / "results/final_test"
PLAN, DONE = OUT / "plan.json", OUT / "DONE"
SEEDS = (1, 2, 3)
U = "unet_lr0.001_e200"
TRUTH = {"rd_gate": ["real"], "rd_truth": ["coherent", "tuned", "spec", "blobs"],
         "rd_gen": ["gen_real_scenes"], "rd_swap": ["eng_objects", "eng_obj_ped", "eng_obj_cyc", "eng_obj_car",
                                                    *(f"swap_{s}" for s in ("scenes", "strength", "background", "snr",
                                                                            "windows", "labels"))],
         "rd_step6": ["real_scene_patch"], "rd_step7": ["real_scene_simobj", "real_scene_patch_all"],
         "rd_step8": ["real_bg_simobj"], "rd_gapladder": ["real_bg_patch_all", "real_patch_shuffled"]}
CURVE = {"a": (25, 50, 100, 250), "b": (25, 50, 100, 250), "c": (25, 50, 100, 250), "d": (50, 100), "e": (25, 100)}
DET2_SOURCES = ("real", "coherent", "tuned", "eng_obj_ped", "real_scene_simobj", "real_scene_patch_all",
                "real_scene_patch", "gen_real_scenes")
# confirmatory contrasts on test: (B, A, expected sign of B - A from val)
CONTRASTS = [
    ("tuned", "coherent", -1), ("gen_real_scenes", "coherent", +1), ("real_scene_simobj", "coherent", +1),
    ("real_scene_patch_all", "real_scene_simobj", +1), ("real_bg_patch_all", "real_scene_patch_all", +1),
    ("real", "real_bg_patch_all", +1), ("real_patch_shuffled", "real_scene_patch_all", -1),
    ("eng_obj_ped", "coherent", -1), ("eng_objects", "coherent", -1), ("blobs", "coherent", -1),
    ("spec", "coherent", -1),
    *[(f"ft_b_n{n}", f"ft_a_n{n}", +1) for n in (25, 50, 100, 250)],
    *[(f"ft_c_n{n}", f"ft_a_n{n}", -1) for n in (25, 50, 100, 250)],
    *[(f"ft_b_n{n}_pooled_draws", f"ft_a_n{n}_pooled_draws", +1) for n in (25, 50)],
    *[(f"ft_b_n{n}", f"ft_a55k_n{n}", +1) for n in (25, 50)],
    *[(f"det2:{b}", f"det2:{a}", s) for b, a, s in (("tuned", "coherent", -1), ("real_scene_simobj", "coherent", +1),
                                                     ("real_scene_patch_all", "real_scene_simobj", +1),
                                                     ("eng_obj_ped", "coherent", -1),
                                                     ("gen_real_scenes", "coherent", +1))],
]
THRESHOLD = 0.044   # |test difference of 3-seed means| (the later pooled rule, the stricter of the two), plus sign


def plan():
    runs = []
    for d, sources in TRUTH.items():
        for s in sources:
            for k in SEEDS:
                name = f"{U}_s{k}" if s == "real" else f"{s}_{U}_s{k}"
                runs.append({"condition": s, "seed": k, "val_json": f"results/{d}/val/{name}.json", "backbone": "unet"})
    ft = [(f"ft_{arm}_n{n}", f"ft_{arm}_n{n}") for arm, ns in CURVE.items() for n in ns]
    ft += [(f"ft_{arm}_n{n}_d{d}", f"ft_{arm}_n{n}_pooled_draws") for arm in "ab" for n in (25, 50) for d in (1, 2)]
    ft += [(f"ft_R{r}_n25", f"ft_R{r}_n25") for r in (1, 2)]
    for src, cond in ft:
        for k in SEEDS:
            runs.append({"condition": cond, "seed": k, "backbone": "unet",
                         "val_json": f"results/rd_gencurve/val/{src}_unet_lr0.001_e20_s{k}.json"})
            if cond.endswith("_pooled_draws") and src.endswith("_d1"):          # draw 0 = the original subset
                base = src.removesuffix("_d1")
                runs.append({"condition": cond, "seed": k, "backbone": "unet",
                             "val_json": f"results/rd_gencurve/val/{base}_unet_lr0.001_e20_s{k}.json"})
    for n in (25, 50):
        for k in SEEDS:
            runs.append({"condition": f"ft_a55k_n{n}", "seed": k, "backbone": "unet",
                         "val_json": f"results/rd_gencurve/val/ft_a55k_n{n}_unet_lr0.001_e220_s{k}.json"})
    for s in DET2_SOURCES:                                   # the selected recipe's run names are resolved at scoring
        for k in SEEDS:
            runs.append({"condition": f"det2:{s}", "seed": k, "backbone": "resnet18", "val_json": None,
                         "det2_source": s, "only_if": "results/rd_det2/gate.json decision == PASS"})
    p = {"rule": f"confirmed on test if sign(B - A) == the val sign AND |B - A| >= {THRESHOLD} (3-seed means); "
                 "Welch 95% CI reported, not gated", "threshold": THRESHOLD,
         "contrasts": [{"B": b, "A": a, "val_sign": s} for b, a, s in CONTRASTS], "runs": runs,
         "earlier_test_use": "rd_gate one-time test, 2026-12-02, commit 205bc10: U-Net seeds 1-2 and TMVA-Net"}
    OUT.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(p, indent=1))
    print(f"{len(runs)} planned checkpoints, {len(CONTRASTS)} contrasts -> {PLAN}")


def resolve(r):
    if r["val_json"] is not None:
        return REPO / r["val_json"]
    sel = json.loads((REPO / "results/rd_det2/selected.json").read_text())
    tag = f"resnet18_lr{float(sel['lr']):g}_e{int(sel['epochs'])}_s{r['seed']}"
    return REPO / "results/rd_det2/val" / (f"{tag}.json" if r["det2_source"] == "real" else f"{r['det2_source']}_{tag}.json")


def status(verbose=True):
    p = json.loads(PLAN.read_text())
    det2_pass = (REPO / "results/rd_det2/gate.json").exists() and \
        json.loads((REPO / "results/rd_det2/gate.json").read_text())["decision"] == "PASS"
    missing = []
    for r in p["runs"]:
        if r["backbone"] == "resnet18" and not det2_pass:
            continue
        try:
            v = resolve(r)
        except FileNotFoundError:
            missing.append(f"{r['condition']} s{r['seed']} (det2 recipe not selected yet)")
            continue
        if not v.exists() or not Path(json.loads(v.read_text())["checkpoint"]).exists():
            missing.append(f"{r['condition']} s{r['seed']}: {v.relative_to(REPO)}")
    if verbose:
        print(f"{len(p['runs']) - len(missing)} of {len(p['runs'])} planned checkpoints present; det2 gate "
              f"{'PASS' if det2_pass else 'not passed (det2 rows excluded)'}")
        for m in missing[:40]:
            print("  missing:", m)
    return p, missing, det2_pass


def score():
    import numpy as np
    import torch
    import yaml
    from scipy import stats
    from scripts.rd_train import GPUData, score as rd_score
    from src.rd_detector import CenterNetRD
    from src.rd_tasks import RDSplit
    if DONE.exists():
        sys.exit(f"the final test was already scored ({DONE}); it is scored once only")
    p, missing, det2_pass = status()
    if not (REPO / "results/rd_det2/gate.json").exists():
        sys.exit("refusing: the second detector's gate is not decided yet (results/rd_det2/gate.json)")
    if missing:
        sys.exit("refusing: planned checkpoints are missing (all seeds must finish first)")
    cfg = yaml.safe_load((REPO / "configs/rd_gate.yaml").read_text())
    dev = torch.device("cuda")
    test = GPUData(RDSplit("carrada", "test"), dev)
    classes = test.split.classes
    rows = []
    for r in p["runs"]:
        if r["backbone"] == "resnet18" and not det2_pass:
            continue
        v = json.loads(resolve(r).read_text())
        m = CenterNetRD(len(classes), cfg["model"]["in_frames"], r["backbone"], cfg["model"]["width"]).to(dev)
        m.load_state_dict(torch.load(v["checkpoint"], map_location=dev, weights_only=True))
        s = rd_score(m, test, cfg["eval"]["top_k"], classes)
        rows.append({**r, "checkpoint": v["checkpoint"], "val_primary": v["primary"], "test_primary": s["primary"],
                     "test": s})
        print(r["condition"], r["seed"], f"val {v['primary']:.4f} test {s['primary']:.4f}", flush=True)
    by = {}
    for r in rows:
        by.setdefault(r["condition"], []).append(r["test_primary"])
    res = []
    for c in p["contrasts"]:
        if c["B"] not in by or c["A"] not in by:
            continue
        x, y = np.array(by[c["A"]]), np.array(by[c["B"]])
        d = y.mean() - x.mean()
        w = stats.ttest_ind(y, x, equal_var=False)
        res.append({**c, "test_diff": float(d), "n": [len(x), len(y)], "welch_p": float(w.pvalue),
                    "confirmed": bool(np.sign(d) == c["val_sign"] and abs(d) >= p["threshold"])})
    (OUT / "test_scores.json").write_text(json.dumps({"rows": rows, "contrasts": res}, indent=1))
    DONE.write_text("scored once\n")
    for c in res:
        print(f"{c['B']} - {c['A']}: {c['test_diff']:+.3f}  {'CONFIRMED' if c['confirmed'] else 'not confirmed'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("plan", "status", "score"))
    ap.add_argument("--i-have-checked-all-seeds-are-done", action="store_true")
    a = ap.parse_args()
    if a.stage == "plan":
        plan()
    elif a.stage == "status":
        status()
    else:
        if not a.i_have_checked_all_seeds_are_done:
            sys.exit("pass --i-have-checked-all-seeds-are-done (the test is scored once)")
        score()
