"""Step 4d checks (docs/notes/rd_engine_prereg.md, "Step 4d"), no training, first N training seeds:

obj_ped / obj_cyc / obj_car: per frame, every scatterer of the swapped class equals eng_objects' and every other
  scatterer (static and the other classes) equals coherent's; render noise as coherent's. Maps are compared up
  to GPU float summation order (< 1e-3 dB). Counts of sequences
  where the swapped class / the map / the boxes differ from coherent.
temporal_noise: with pieces {"temporal"} the class reproduces eng_temporal (maps, boxes), with {"noise"} eng_noise;
  with both, the clouds and boxes equal eng_temporal's and the noise is the power-domain kind.

    python scripts/rd_engine2_check.py [--n 20]       -> results/rd_swap/checks_engine2.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.rd_engine import engine_simulator  # noqa: E402
from src.rd_engine2 import OLD_CLASS, engine2_simulator  # noqa: E402
from src.rd_synth import SEED0, _objects  # noqa: E402

FIELDS = ("x", "y", "z", "vx", "vy", "vz", "rcs_dbsm", "phase0", "object_id", "class_id", "is_static")


def run(sim):
    sim.trace = []
    o = sim.gen_sequence()
    return sim.trace, o


def sub(cloud, mask):
    return torch.cat([getattr(cloud, k)[mask].double() for k in FIELDS])


def eq(a, b):
    return a.shape == b.shape and bool(torch.equal(a, b))


def same_map(a, b, tol=1e-3):
    """Maps equal up to GPU float summation order (dB)."""
    return a.shape == b.shape and float((a - b).abs().max()) < tol


def boxes_equal(la, lb):
    return all(np.array_equal(_objects(a), _objects(b)) for a, b in zip(la, lb))


def one_class(name, seeds):
    k = OLD_CLASS[name]
    r = {"swapped_class_equals_eng_objects": True, "rest_equals_coherent": True, "render_noise_rng_equal": True,
         "sequences_with_swapped_class": 0, "sequences_map_differs": 0, "sequences_boxes_differ": 0}
    for s in seeds:
        tc, oc = run(engine_simulator(None, s))
        to, _ = run(engine_simulator("objects", s))
        tv, ov = run(engine2_simulator(name, s))
        has = False
        for fc, fo, fv in zip(tc, to, tv):
            cv, co, cc = fv["cloud"], fo["cloud"], fc["cloud"]
            has |= bool((cv.class_id[~cv.is_static] == k).any())
            r["swapped_class_equals_eng_objects"] &= eq(sub(cv, (cv.class_id == k) & ~cv.is_static),
                                                        sub(co, (co.class_id == k) & ~co.is_static))
            r["rest_equals_coherent"] &= eq(sub(cv, (cv.class_id != k) | cv.is_static),
                                            sub(cc, (cc.class_id != k) | cc.is_static))
            r["render_noise_rng_equal"] &= eq(fv["rng"], fc["rng"])
        r["sequences_with_swapped_class"] += int(has)
        r["sequences_map_differs"] += int(not same_map(ov["x"], oc["x"]))
        r["sequences_boxes_differ"] += int(not boxes_equal(ov["labels"], oc["labels"]))
    return r


def temporal_noise(seeds):
    r = {"temporal_only_reproduces_eng_temporal": True, "noise_only_reproduces_eng_noise": True,
         "both_clouds_equal_eng_temporal": True, "both_boxes_equal_eng_temporal": True, "both_noise_kind_power": True,
         "max_abs_diff_db_vs_eng_temporal": 0.0, "max_abs_diff_db_vs_eng_noise": 0.0}
    for s in seeds:
        tt, ot = run(engine_simulator("temporal", s))
        _, on = run(engine_simulator("noise", s))
        _, o1 = run(engine2_simulator("temporal_noise", s, pieces={"temporal"}))
        _, o2 = run(engine2_simulator("temporal_noise", s, pieces={"noise"}))
        tb, ob = run(engine2_simulator("temporal_noise", s))
        r["temporal_only_reproduces_eng_temporal"] &= same_map(o1["x"], ot["x"]) and boxes_equal(o1["labels"], ot["labels"])
        r["noise_only_reproduces_eng_noise"] &= same_map(o2["x"], on["x"]) and boxes_equal(o2["labels"], on["labels"])
        r["both_clouds_equal_eng_temporal"] &= all(eq(sub(a["cloud"], a["cloud"].x == a["cloud"].x),
                                                      sub(b["cloud"], b["cloud"].x == b["cloud"].x))
                                                   for a, b in zip(tb, tt))
        r["both_boxes_equal_eng_temporal"] &= boxes_equal(ob["labels"], ot["labels"])
        r["both_noise_kind_power"] &= all(f["noise"] == "power_g2" for f in tb)
        r["max_abs_diff_db_vs_eng_temporal"] = max(r["max_abs_diff_db_vs_eng_temporal"],
                                                   float((ob["x"] - ot["x"]).abs().max()))
        r["max_abs_diff_db_vs_eng_noise"] = max(r["max_abs_diff_db_vs_eng_noise"],
                                                float((ob["x"] - on["x"]).abs().max()))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    seeds = [SEED0["train"] + i for i in range(a.n)]
    out = {"seeds": a.n}
    for name in OLD_CLASS:
        out[name] = one_class(name, seeds)
        print(name, json.dumps(out[name]), flush=True)
    out["temporal_noise"] = temporal_noise(seeds)
    print("temporal_noise", json.dumps(out["temporal_noise"]), flush=True)
    (REPO / "results" / "rd_swap" / "checks_engine2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
