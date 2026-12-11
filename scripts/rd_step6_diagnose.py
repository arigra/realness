"""Step 6 check (docs/notes/rd_step6_prereg.md), after the result: on REAL VAL, for each real class, how many real
objects are found at all and what class the model calls them -- the definition of scripts/rd_step5_diagnose.py's
`found` (some detection of ANY class with score >= thr within 4 cells of the box centre, Doppler circular; the
nearest one's class), now for all 3 classes. Tests the shortcut reading "real-looking = car/cyclist": if it holds,
real pedestrians are found but called car or cyclist. Never test.  -> results/rd_step6/diag/found.json

    python scripts/rd_step6_diagnose.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_step5_diagnose import NAMES, RADIUS, RUN, THRESHOLDS  # noqa: E402
from scripts.rd_train import GPUData, predict  # noqa: E402
from src.rd_detector import CenterNetRD  # noqa: E402
from src.rd_synth import D  # noqa: E402
from src.rd_tasks import RDSplit  # noqa: E402

OUT = REPO / "results/rd_step6/diag"
MODELS = {"real-trained (gate, seed 1)": REPO / f"data/rd_gate/runs/{RUN}/final.pt",
          "coherent (seed 1)": REPO / f"data/rd_truth/runs/coherent_{RUN}/final.pt",
          "real_scene_patch": REPO / f"data/rd_step6/runs/real_scene_patch_{RUN}/final.pt"}


def main():
    cfg = yaml.safe_load((REPO / "configs/rd_gate.yaml").read_text())
    dev = torch.device("cuda")
    val = GPUData(RDSplit("carrada", "val"), dev)
    gts = [np.asarray(g, float).reshape(-1, 5) for g in val.gts]
    out = {}
    for model, path in MODELS.items():
        m = CenterNetRD(3, cfg["model"]["in_frames"], "unet", cfg["model"]["width"]).to(dev)
        m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
        dets = [np.asarray(d, float).reshape(-1, 8) for d in predict(m, val, cfg["eval"]["top_k"])]
        res = {}
        for k in range(3):
            for thr in THRESHOLDS:
                n, called = 0, {c: 0 for c in NAMES}
                for g, d in zip(gts, dets):
                    d = d[d[:, 1] >= thr]
                    for obj in g[g[:, 0] == k]:
                        n += 1
                        if not len(d):
                            continue
                        cr, cd = (obj[1] + obj[3]) / 2, (obj[2] + obj[4]) / 2
                        dd = np.abs(d[:, 3] - cd)
                        dist = np.hypot(d[:, 2] - cr, np.minimum(dd, D - dd))
                        if dist.min() <= RADIUS:
                            called[NAMES[int(d[np.argmin(dist), 0])]] += 1
                f = sum(called.values())
                res[f"{NAMES[k]} @score>={thr}"] = {"real objects": n, "found (any class)": f,
                                                    "found %": round(100 * f / n, 1),
                                                    **{f"called {c}": v for c, v in called.items()}}
        out[model] = res
        print(model, json.dumps(res), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "found.json").write_text(json.dumps({"radius_cells": RADIUS, "found": out}, indent=1))


if __name__ == "__main__":
    main()
