"""Progress and results of the data-size curve (docs/notes/rd_gencurve_prereg.md). Standard library only.

    python3 scripts/rd_gencurve_report.py
"""
import glob
import json
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[1]
C = ("pedestrian", "cyclist", "car")


def latest(pattern):
    """(pct, primary, ped, cyc, car) of the newest real-val checkpoint, or None."""
    for f in sorted(glob.glob(str(REPO / pattern))):
        rows = [json.loads(line) for line in open(f)]
        if rows:
            r = rows[-1]["real_val"]
            return (rows[-1]["pct"], r["primary"], *(mean(r[f"centre_ap@{q}/{c}"] for q in (1, 2, 4)) for c in C))
    return None


def fmt(x):
    return "      -" if x is None else f"{x[0]:3d}% {x[1]:.3f} ({x[2]:.2f}/{x[3]:.2f}/{x[4]:.2f})"


def main():
    print("primary (ped/cyc/car) at the newest checkpoint; 100% = the result")
    print(f"{'N':>4s}  {'DiT snapshot (gate)':24s} {'gen only (c pretrain)':28s} {'a: real-N':28s} "
          f"{'b: coherent + real-N':28s} {'c: gen + real-N':28s} {'gen-sim only (d pretrain)':28s} "
          f"{'d: gen-sim + real-N':28s} {'transplant only (e pretrain)':28s} {'e: transplant + real-N':28s}")
    for n in (50, 250, 25, 100):
        sel = REPO / f"results/rd_gencurve/realism_n{n}.json"
        ch = json.loads(sel.read_text()).get("chosen") if sel.exists() else None
        dit = f"{ch['key']} ({'pass' if ch['accepted'] else 'FAIL'})" if ch else "-"
        row = [latest(f"results/rd_gen/runs/gen_n{n}_*_s1/curve.jsonl")]
        row += [latest(f"results/rd_gencurve/runs/ft_{a}_n{n}_*_s1/curve.jsonl") for a in "abc"]
        row += [latest(f"results/rd_gen/runs/gen_simscenes_n{n}_*_s1/curve.jsonl"),
                latest(f"results/rd_gencurve/runs/ft_d_n{n}_*_s1/curve.jsonl"),
                latest(f"results/rd_gen/runs/transplant_n{n}_*_s1/curve.jsonl"),
                latest(f"results/rd_gencurve/runs/ft_e_n{n}_*_s1/curve.jsonl")]
        print(f"{n:4d}  {dit:24s} " + " ".join(f"{fmt(x):28s}" for x in row))
    for s in (1, 2):
        print(f"gen_real_scenes seed {s}: {fmt(latest(f'results/rd_gen/runs/gen_real_scenes_*_s{s}/curve.jsonl'))}")


if __name__ == "__main__":
    main()
