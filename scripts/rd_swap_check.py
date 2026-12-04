"""Step 4 checks (docs/notes/rd_swap_prereg.md), no training:

1. reproduction: src/rd_swaps.py with no swap reproduces the step-2 coherent training set (first N sequences of
   train.npz: maps after the same normalisation, and the boxes);
2. isolation: for each swap and the first N training seeds, what differs from coherent, part by part: the render
   noise (the shared generator's state before every render call), the static scene (geometry; level = RCS + the
   calibration's static offset), the objects (geometry; level), the map and the boxes.

    python scripts/rd_swap_check.py [--n 10]                -> results/rd_swap/checks.json
    python scripts/rd_swap_check.py --reverse [--n 10]      -> results/rd_swap/checks_reverse.json
      (reverse swaps, src/rd_reverse.py: the same against the step-2 tuned set; render noise = the noise maps,
      phases = the per-frame phase draws)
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
from src.rd_swaps import SWAPS, swap_simulator  # noqa: E402
from src.rd_synth import OUT, SEED0, SEQ_LEN, _objects  # noqa: E402

GEOM = ("x", "y", "z", "vx", "vy", "vz", "phase0")


def trace(swap, seed):
    sim = swap_simulator(swap, seed)
    rec, render = [], sim.renderer.render

    def recording(cloud, ego):
        state = sim.renderer.g.get_state().clone()
        out = render(cloud, ego)
        rec.append((state, cloud, out))
        return out

    sim.renderer.render = recording
    o = sim.gen_sequence()
    return sim, rec, o


def parts(sim, cloud):
    s = cloud.is_static
    cal = sim.calibration
    return {"static_geometry": torch.cat([getattr(cloud, k)[s].float() for k in GEOM]),
            "static_level": cloud.rcs_dbsm[s] + cal.static_offset_db,
            "object_geometry": torch.cat([getattr(cloud, k)[~s].float() for k in GEOM]),
            "object_level": cloud.rcs_dbsm[~s] + cal.target_offset_db}


def same(a, b):
    return a.shape == b.shape and bool(torch.equal(a, b))


def isolation(swap, seeds):
    keys = ("render_noise_rng", "static_geometry", "static_level", "object_geometry", "object_level", "map", "boxes")
    differs = {k: 0 for k in keys}
    extra = {"strength_shift_constant_per_object_frame": True, "max_map_abs_diff": 0.0}
    for seed in seeds:
        sb, rb, ob = trace(None, seed)
        ss, rs, os_ = trace(swap, seed)
        d = {k: False for k in keys}
        for (stb, cb, xb), (sts, cs_, xs), lb, ls in zip(rb, rs, ob["labels"], os_["labels"]):
            d["render_noise_rng"] |= not same(stb, sts)
            pb, ps = parts(sb, cb), parts(ss, cs_)
            for k in pb:
                d[k] |= not same(pb[k], ps[k])
            d["map"] |= not same(xb, xs)
            if xb.shape == xs.shape:
                extra["max_map_abs_diff"] = max(extra["max_map_abs_diff"], float((xb - xs).abs().max()))
            d["boxes"] |= not np.array_equal(_objects(lb), _objects(ls))
            if swap == "strength" and same(pb["object_geometry"], ps["object_geometry"]):
                oid_b = cb.object_id[~cb.is_static]
                shift = ps["object_level"] - pb["object_level"]
                for oid in oid_b.unique():
                    v = shift[oid_b == oid]
                    extra["strength_shift_constant_per_object_frame"] &= bool((v - v[0]).abs().max() < 1e-3)
        for k in keys:
            differs[k] += int(d[k])
    return {"seeds": len(seeds), "sequences_where_part_differs": differs,
            **({k: v for k, v in extra.items() if swap == "strength" or k != "strength_shift_constant_per_object_frame"})}


def reproduction(n):
    z = np.load(OUT["coherent"] / "train.npz")
    info = json.loads((OUT["coherent"] / "info.json").read_text())
    bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
    max_diff, boxes_equal = 0.0, True
    for i in range(n):
        o = swap_simulator(None, SEED0["train"] + i).gen_sequence()
        x = o["x"].float().cpu().numpy()
        x = (x - info["source_train_mean"]) / info["source_train_std"] * info["real_train_input_std"] \
            + info["real_train_input_mean"]
        max_diff = max(max_diff, float(np.abs(x - z["rd"][i * SEQ_LEN:(i + 1) * SEQ_LEN]).max()))
        for j, t in enumerate(range(4, SEQ_LEN)):
            k = i * (SEQ_LEN - 4) + j
            boxes_equal &= bool(np.array_equal(_objects(o["labels"][t]), z["objs"][bounds[k]:bounds[k + 1]]))
    return {"sequences": n, "max_abs_diff_normalised_map": max_diff, "boxes_equal": boxes_equal}


def rev_trace(swap, seed):
    from src.rd_reverse import reverse_simulator
    sim = reverse_simulator(swap, seed)
    sim.trace = []
    o = sim.gen_sequence()
    return sim.trace, o


def rev_isolation(swap, seeds):
    keys = ("render_noise", "phases", "static_geometry", "static_level", "object_geometry", "object_level", "map",
            "boxes")
    differs = {k: 0 for k in keys}
    for seed in seeds:
        tb, ob = rev_trace(None, seed)
        ts, os_ = rev_trace(swap, seed)
        d = {k: False for k in keys}
        for fb, fs, lb, ls, xb, xs in zip(tb, ts, ob["labels"], os_["labels"], ob["x"], os_["x"]):
            d["render_noise"] |= not same(fb["noise"], fs["noise"])
            for k in ("phases", "static_geometry", "static_level", "object_geometry", "object_level"):
                d[k] |= not same(fb[k], fs[k])
            d["map"] |= not same(xb, xs)
            d["boxes"] |= not np.array_equal(_objects(lb), _objects(ls))
        for k in keys:
            differs[k] += int(d[k])
    return {"seeds": len(seeds), "sequences_where_part_differs": differs}


def rev_reproduction(n):
    from src.rd_reverse import reverse_simulator
    z = np.load(OUT["tuned"] / "train.npz")
    info = json.loads((OUT["tuned"] / "info.json").read_text())
    bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
    max_diff, boxes_equal = 0.0, True
    for i in range(n):
        o = reverse_simulator(None, SEED0["train"] + i).gen_sequence()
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
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    seeds = [SEED0["train"] + i for i in range(a.n)]
    if a.reverse:
        t0 = time.time()
        out = {"reproduction_of_step2_tuned": rev_reproduction(a.n)}
        print(json.dumps(out, indent=1), flush=True)
        for s in SWAPS:
            out[s] = rev_isolation(s, seeds)
            print(s, json.dumps(out[s]), f"{time.time() - t0:.0f}s", flush=True)
        p = REPO / "results" / "rd_swap" / "checks_reverse.json"
        p.write_text(json.dumps(out, indent=1))
        return
    t0 = time.time()
    out = {"reproduction_of_step2_coherent": reproduction(a.n)}
    print(json.dumps(out, indent=1), flush=True)
    for s in SWAPS:
        out[s] = isolation(s, seeds)
        print(s, json.dumps(out[s]), f"{time.time() - t0:.0f}s", flush=True)
    p = REPO / "results" / "rd_swap" / "checks.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
