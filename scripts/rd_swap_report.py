"""Step 4 report (docs/notes/rd_swap_prereg.md): for every finished swap run (and the step-2 references), on REAL
VAL only, from the final checkpoint: primary, per-class primary (centre AP over radii 1/2/4), class-agnostic centre
AP at radius 4, and the difference to the coherent mean / coherent seed 1. Never loads test.

    python scripts/rd_swap_report.py [--device cpu]     -> results/rd_swap/report.json (+ printed table)
On CPU the model runs in float32 (no autocast): "recorded_primary" (from the GPU run) shows the difference.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_train import GPUData, predict  # noqa: E402
from src.rd_detector import CenterNetRD  # noqa: E402
from src.rd_metric import evaluate  # noqa: E402
from src.rd_tasks import RDSplit  # noqa: E402

COHERENT_MEAN, COHERENT_S1, BAR = 0.1650, 0.1785, 0.042
RUNS = [("step2", REPO / "data/rd_truth/runs", REPO / "results/rd_truth/val"),
        ("step4", REPO / "data/rd_swap/runs", REPO / "results/rd_swap/val")]


def agnostic(rows, width):
    return [np.concatenate([np.zeros((len(x), 1)), x[:, 1:]], 1) if len(x) else np.zeros((0, width)) for x in rows]


def main():
    cfg = yaml.safe_load((REPO / "configs/rd_gate.yaml").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    dev = torch.device(ap.parse_args().device)
    val = GPUData(RDSplit("carrada", "val"), dev)
    classes = val.split.classes
    out_p = REPO / "results/rd_swap/report.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    for step, run_dir, val_dir in RUNS:
        for vj in sorted(val_dir.glob("*.json")):
            name = vj.stem
            if name in out or not (run_dir / name / "final.pt").exists():
                continue
            m = CenterNetRD(len(classes), cfg["model"]["in_frames"], "unet", cfg["model"]["width"]).to(dev)
            m.load_state_dict(torch.load(run_dir / name / "final.pt", map_location=dev, weights_only=True))
            dets = [np.asarray(d, float).reshape(-1, 8) for d in predict(m, val, cfg["eval"]["top_k"])]
            gts = [np.asarray(g, float).reshape(-1, 5) for g in val.gts]
            s = evaluate(dets, gts, classes)
            a = evaluate(agnostic(dets, 8), agnostic(gts, 5), ("object",))
            r = {"step": step, "primary": s["primary"],
                 **{f"{c}_primary": float(np.mean([s[f"centre_ap@{q:g}/{c}"] for q in (1, 2, 4)])) for c in classes},
                 "agnostic_centre_ap@4": a["centre_ap@4"],
                 "recorded_primary": json.loads(vj.read_text())["primary"], "device": dev.type}
            r["minus_coherent_mean"] = r["primary"] - COHERENT_MEAN
            r["minus_coherent_s1"] = r["primary"] - COHERENT_S1
            r["matters (|minus_coherent_mean| > 0.042)"] = bool(abs(r["minus_coherent_mean"]) > BAR)
            out[name] = r
            out_p.write_text(json.dumps(out, indent=1))
    print(f"{'run':40s} primary   ped    cyc    car   agn@4  -coh_mean  -coh_s1  matters")
    for n, r in out.items():
        print(f"{n:40s} {r['primary']:.4f} {r['pedestrian_primary']:.3f} {r['cyclist_primary']:.3f} "
              f"{r['car_primary']:.3f} {r['agnostic_centre_ap@4']:.3f} {r['minus_coherent_mean']:+.4f} "
              f"{r['minus_coherent_s1']:+.4f} {r['matters (|minus_coherent_mean| > 0.042)']}")


if __name__ == "__main__":
    main()
