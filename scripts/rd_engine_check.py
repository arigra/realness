"""Step 4c checks (docs/notes/rd_engine_prereg.md), no training:

1. reproduction: src/rd_engine.py with no engine piece swapped reproduces the step-2 coherent training set (first N
   sequences of train.npz: maps after the same normalisation, and the boxes);
2. isolation: for each engine piece and the first N training seeds, what differs from coherent, part by part: the
   render noise (kind, and the shared generator's state before every render), the static scene (geometry, phases,
   level), the objects (geometry, phases, level), the map and the boxes.

    python scripts/rd_engine_check.py [--n 10]        -> results/rd_swap/checks_engine.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.rd_engine import ENGINES, engine_simulator  # noqa: E402
from src.rd_synth import OUT, SEED0, SEQ_LEN, _objects  # noqa: E402

GEOM = ("x", "y", "z", "vx", "vy", "vz")
KEYS = ("render_noise", "static_geometry", "static_phases", "static_level", "object_geometry", "object_phases",
        "object_level", "map", "boxes")


def trace(engine, seed):
    sim = engine_simulator(engine, seed)
    sim.trace = []
    o = sim.gen_sequence()
    return sim.trace, o


def parts(cloud):
    s = cloud.is_static
    return {"static_geometry": torch.cat([getattr(cloud, k)[s].float() for k in GEOM]),
            "static_phases": cloud.phase0[s], "static_level": cloud.rcs_dbsm[s],
            "object_geometry": torch.cat([getattr(cloud, k)[~s].float() for k in GEOM]),
            "object_phases": cloud.phase0[~s], "object_level": cloud.rcs_dbsm[~s]}


def same(a, b):
    return a.shape == b.shape and bool(torch.equal(a, b))


def isolation(engine, seeds):
    differs = {k: 0 for k in KEYS}
    extra = {"max_map_abs_diff_db": 0.0, "object_scatterers_per_frame_base": 0, "object_scatterers_per_frame_swap": 0,
             "frames": 0}
    for seed in seeds:
        tb, ob = trace(None, seed)
        ts, os_ = trace(engine, seed)
        d = {k: False for k in KEYS}
        for fb, fs, lb, ls, xb, xs in zip(tb, ts, ob["labels"], os_["labels"], ob["x"], os_["x"]):
            d["render_noise"] |= fb["noise"] != fs["noise"] or not same(fb["rng"], fs["rng"])
            pb, ps = parts(fb["cloud"]), parts(fs["cloud"])
            for k in pb:
                d[k] |= not same(pb[k], ps[k])
            d["map"] |= not same(xb, xs)
            extra["max_map_abs_diff_db"] = max(extra["max_map_abs_diff_db"], float((xb - xs).abs().max()))
            d["boxes"] |= not np.array_equal(_objects(lb), _objects(ls))
            extra["object_scatterers_per_frame_base"] += int((~fb["cloud"].is_static).sum())
            extra["object_scatterers_per_frame_swap"] += int((~fs["cloud"].is_static).sum())
            extra["frames"] += 1
        for k in KEYS:
            differs[k] += int(d[k])
    f = extra.pop("frames")
    for k in ("object_scatterers_per_frame_base", "object_scatterers_per_frame_swap"):
        extra[k] = round(extra[k] / f, 1)
    return {"seeds": len(seeds), "sequences_where_part_differs": differs, **extra}


def reproduction(n):
    z = np.load(OUT["coherent"] / "train.npz")
    info = json.loads((OUT["coherent"] / "info.json").read_text())
    bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
    max_diff, boxes_equal = 0.0, True
    for i in range(n):
        o = engine_simulator(None, SEED0["train"] + i).gen_sequence()
        x = o["x"].float().cpu().numpy()
        x = (x - info["source_train_mean"]) / info["source_train_std"] * info["real_train_input_std"] \
            + info["real_train_input_mean"]
        max_diff = max(max_diff, float(np.abs(x - z["rd"][i * SEQ_LEN:(i + 1) * SEQ_LEN]).max()))
        for j, t in enumerate(range(4, SEQ_LEN)):
            k = i * (SEQ_LEN - 4) + j
            boxes_equal &= bool(np.array_equal(_objects(o["labels"][t]), z["objs"][bounds[k]:bounds[k + 1]]))
    return {"sequences": n, "max_abs_diff_normalised_map": max_diff,
            "max_abs_diff_db": max_diff / info["real_train_input_std"] * info["source_train_std"],
            "boxes_equal": boxes_equal}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    seeds = [SEED0["train"] + i for i in range(a.n)]
    t0 = time.time()
    out = {"reproduction_of_step2_coherent": reproduction(a.n)}
    print(json.dumps(out, indent=1), flush=True)
    for e in ENGINES:
        out[e] = isolation(e, seeds)
        print(e, json.dumps(out[e]), f"{time.time() - t0:.0f}s", flush=True)
    p = REPO / "results" / "rd_swap" / "checks_engine.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
