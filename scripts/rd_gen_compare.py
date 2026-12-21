"""Newest real-val checkpoint of one run (default gen_n50) next to the other runs at the same step (overall and per
class; per-class AP = centre AP averaged over radii 1/2/4; mean over seeds where a run has several).

    python3 scripts/rd_gen_compare.py [gen_n50 | real_n50 | gen_real_scenes]      (standard library only: runs on the login node too)
"""
import glob
import json
import sys
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[1]
C = ("pedestrian", "cyclist", "car")
RUNS = {"gen_n50": "results/rd_gen/runs/gen_n50_*_s1/curve.jsonl",
        "real_n50": "results/rd_gen/runs/real_n50_*_s1/curve.jsonl",
        "gen_real_scenes": "results/rd_gen/runs/gen_real_scenes_*_s1/curve.jsonl",
        "real (gate s0-2)": "results/rd_gate/runs/unet_lr0.001_e200_s[012]/val_curve.jsonl",
        "coherent": "results/rd_truth/runs/coherent_*/curve.jsonl",
        "tuned": "results/rd_truth/runs/tuned_*/curve.jsonl",
        "real_scene_simobj": "results/rd_step7/runs/real_scene_simobj_*/curve.jsonl",
        "real_scene_patch_all": "results/rd_step7/runs/real_scene_patch_all_*/curve.jsonl"}


def curves(pattern):
    out = []
    for f in sorted(glob.glob(str(REPO / pattern))):
        rows = {}
        for line in open(f):
            d = json.loads(line)
            r = d.get("real_val", d)
            if "primary" in r:
                rows[d["step"]] = [r["primary"]] + [mean(r[f"centre_ap@{q}/{c}"] for q in (1, 2, 4)) for c in C]
        out.append(rows)
    return out


def main():
    focus = sys.argv[1] if len(sys.argv) > 1 else "gen_n50"
    gen = curves(RUNS[focus])
    if not gen or not gen[0]:
        print(f"{focus}: no checkpoint scored yet")
        return
    step = max(gen[0])
    print(f"real val, step {step} of 50,000 (checkpoint {step // 500}%)")
    print(f"{'run':24s} {'n':>2s} {'primary':>8s} {'ped':>6s} {'cyc':>6s} {'car':>6s}")
    for name, pattern in RUNS.items():
        v = [c[step] for c in curves(pattern) if step in c]
        if v:
            m = [mean(col) for col in zip(*v)]
            print(f"{name:24s} {len(v):2d} {m[0]:8.3f} {m[1]:6.3f} {m[2]:6.3f} {m[3]:6.3f}")
    print(f"{focus} so far:", "  ".join(f"{s // 500}%: {gen[0][s][0]:.3f}" for s in sorted(gen[0])))


if __name__ == "__main__":
    main()
