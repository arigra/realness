"""Step 5 (docs/notes/rd_step5_prereg.md): choose the power shares of car_fixed / cyc_fixed (src/rd_step5.py) so the
mean signal profiles match REAL TRAIN. Per grid point: the first N training seeds of the set (30,000,000 + i), the
class's labelled objects in frames 4..11 (the frames t of the training samples), the average shape patch around the
signal peak exactly as scripts/rd_patches.py (shape = (x - floor) / (peak - floor), invariant to the set's affine
normalisation, so raw dB maps are used). Distance = mean |sim - real| over the range profile (31 cells) and the
Doppler profile (21 cells) through the peak; real = results/rd_patches/patches.npz. The grid point with the smallest
distance is chosen. Reference row: coherent (shares ~0). No val, no test, no detector score.

    python scripts/rd_step5_calibrate.py [--n 150] [--name car_fixed --rim 0.1,0.25]   (parts, run in parallel)
                                                      -> results/rd_step5/calibration_part_*.json
    python scripts/rd_step5_calibrate.py --merge     -> results/rd_step5/calibration.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_patches import HD, HR, patches, width  # noqa: E402
from src import rd_step5 as S  # noqa: E402
from src.rd_synth import SEED0, SEQ_LEN, _objects  # noqa: E402
from src.rd_tasks import N_FRAMES  # noqa: E402

GRIDS = {"car_fixed": ("car", {"rim": (1e-6, 0.1, 0.25, 0.5), "body": (1e-6, 0.25, 0.5, 1.0)}),
         "cyc_fixed": ("cyclist", {"rim": (0.30, 0.45, 0.6, 0.75), "feet": (1e-6, 0.10)})}


class Split:
    def __init__(self, name, params, n):
        rd, idx, objs = [], [], []
        for i in range(n):
            o = S.step5_simulator(name, SEED0["train"] + i, params=params).gen_sequence()
            base = len(rd)
            rd.extend(o["x"].float().cpu().numpy())
            for t in range(N_FRAMES - 1, SEQ_LEN):
                idx.append(base + t)
                objs.append(_objects(o["labels"][t]))
        self.rd, self.sample_idx, self.objects = np.stack(rd), np.array(idx), objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--name", default=None)
    ap.add_argument("--rim", default=None, help="subset of the rim grid (comma-separated)")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge()
    real = np.load(REPO / "results/rd_patches/patches.npz")
    for name, (cls, grid) in GRIDS.items():
        if a.name and name != a.name:
            continue
        rp = real[f"real|{cls}"]
        rows = []
        rims = [float(v) for v in a.rim.split(",")] if a.rim else grid["rim"]
        for vals in itertools.product(rims, *list(grid.values())[1:]):
            p = dict(zip(grid, vals))
            s, _, _ = patches(Split(name, p, a.n))[cls]
            m = s.mean(0)
            d = float(np.abs(np.concatenate([m[:, HD] - rp[:, HD], m[HR, :] - rp[HR, :]])).mean())
            rows.append({"params": p, "n": len(s), "L1": d, "half_height_range": width(m[:, HD]),
                         "half_height_doppler": width(m[HR, :]),
                         "range_profile": m[:, HD].round(3).tolist(), "doppler_profile": m[HR, :].round(3).tolist()})
            print(name, p, f"n={len(s)} L1={d:.4f} half-height {rows[-1]['half_height_range']} x "
                  f"{rows[-1]['half_height_doppler']}", flush=True)
        part = REPO / f"results/rd_step5/calibration_part_{name}_{a.rim or 'all'}.json"
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_text(json.dumps({"name": name, "class": cls, "n_seeds": a.n, "rows": rows,
                                    "real_range_profile": rp[:, HD].round(3).tolist(),
                                    "real_doppler_profile": rp[HR, :].round(3).tolist()}, indent=1))


def merge():
    out = {}
    for f in sorted((REPO / "results/rd_step5").glob("calibration_part_*.json")):
        d = json.loads(f.read_text())
        o = out.setdefault(d["name"], {k: v for k, v in d.items() if k not in ("rows", "name")} | {"rows": []})
        o["rows"] += d["rows"]
    for name, o in out.items():
        o["grid"] = {k: list(v) for k, v in GRIDS[name][1].items()}
        assert len(o["rows"]) == np.prod([len(v) for v in o["grid"].values()]), f"{name}: grid incomplete"
        best = min(o["rows"], key=lambda r: r["L1"])
        o["chosen"] = best["params"]
        print(name, "chosen", best["params"], f"L1 {best['L1']:.4f}")
    (REPO / "results/rd_step5/calibration.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
