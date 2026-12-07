"""Object footprints per class, in the real CARRADA training split (and its two halves, by sequence) and in every
synthetic set, on the training samples the detector sees (RD-task caches: maps normalised to the real input's
mean/std; a sample = frames t-4..t, its labels at t). CPU only; never val or test.

Per labelled object (box [r1, d1, r2, d2], inclusive, in frame t):
  range_extent     r2 - r1 + 1 (cells)
  doppler_extent   d2 - d1 + 1 (cells)
  peak_snr         max of the box minus the local noise: the median of the ring around the box (box grown by 10
                   cells on each side, minus the box grown by 2; range clipped, Doppler circular), input units
  frame_change     mean over the 4 consecutive frame pairs of t-4..t of the mean |x_k - x_(k-1)| over the box grown
                   by 2 (in frame t's position; range clipped, Doppler circular), input units
  range_position   box centre row (r1 + r2) / 2
Per sample and class:
  objects_per_frame  number of labelled objects of the class in frame t (zeros included)

Real halves: the 18 real training sequences sorted by name, half A = every other one starting at the first (9),
half B = the rest (9), as scripts/rd_realism.py.

    python scripts/rd_footprints.py [--sets a,b]   -> results/rd_metric/footprints.json (median, IQR, n),
                                                      results/rd_metric/footprints_values.npz (all values)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import rd_engine, rd_engine2, rd_reverse, rd_swaps, rd_synth  # noqa: E402
from src.rd_tasks import N_FRAMES, RDSplit  # noqa: E402

CLASSES = ("pedestrian", "cyclist", "car")
OBJ_PROPS = ("range_extent", "doppler_extent", "peak_snr", "frame_change", "range_position")
PROPS = OBJ_PROPS + ("objects_per_frame",)
OUT = REPO / "results" / "rd_metric"
MODULES = (rd_engine2, rd_engine, rd_reverse, rd_swaps)
SETS = (["coherent", "tuned", "spec", "blobs"] + list(rd_swaps.OUT) + list(rd_reverse.OUT) + list(rd_engine.OUT)
        + list(rd_engine2.OUT))
RING, GROW = 10, 2


def load(name):
    if name == "real":
        return RDSplit("carrada", "train")
    mod = next((m for m in MODULES if name in m.OUT), rd_synth)
    return mod.RDCache(name, "train")


def footprints(split, mask=None):
    """{class: {prop: values}} for the samples in mask (all if None)."""
    rd, idx, objs = split.rd, np.asarray(split.sample_idx), split.objects
    R, D = rd.shape[1:]
    keep = np.arange(len(idx)) if mask is None else np.nonzero(mask)[0]
    out = {c: {p: [] for p in PROPS} for c in CLASSES}
    for i in keep:
        t, ob = idx[i], np.asarray(objs[i]).reshape(-1, 5)
        frame = rd[t]
        for k, c in enumerate(CLASSES):
            out[c]["objects_per_frame"].append(int((ob[:, 0] == k).sum()) if len(ob) else 0)
        for cls, r1, d1, r2, d2 in ob:
            c = out[CLASSES[cls]]
            c["range_extent"].append(r2 - r1 + 1)
            c["doppler_extent"].append(d2 - d1 + 1)
            c["range_position"].append((r1 + r2) / 2)
            rows = np.arange(max(r1 - RING, 0), min(r2 + RING, R - 1) + 1)
            cols = np.arange(d1 - RING, d2 + RING + 1)
            ring = frame[np.ix_(rows, cols % D)]
            inner = ((rows[:, None] >= r1 - GROW) & (rows[:, None] <= r2 + GROW)
                     & (cols[None, :] >= d1 - GROW) & (cols[None, :] <= d2 + GROW))
            c["peak_snr"].append(float(frame[r1:r2 + 1][:, np.arange(d1, d2 + 1) % D].max() - np.median(ring[~inner])))
            pr = np.arange(max(r1 - GROW, 0), min(r2 + GROW, R - 1) + 1)
            pc = np.arange(d1 - GROW, d2 + GROW + 1) % D
            patch = rd[t - N_FRAMES + 1:t + 1][:, pr][:, :, pc]
            c["frame_change"].append(float(np.abs(np.diff(patch, axis=0)).mean()))
    return {c: {p: np.asarray(v, float) for p, v in d.items()} for c, d in out.items()}


def summary(fp):
    return {c: {p: {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
                    "q75": float(np.percentile(v, 75)), "n": int(len(v))} if len(v) else {"n": 0}
                for p, v in d.items()} for c, d in fp.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=",".join(SETS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    js_p, npz_p = OUT / "footprints.json", OUT / "footprints_values.npz"
    js = json.loads(js_p.read_text()) if js_p.exists() else {}
    vals = dict(np.load(npz_p)) if npz_p.exists() else {}

    def put(name, fp):
        js[name] = summary(fp)
        for c, d in fp.items():
            for p, v in d.items():
                vals[f"{name}|{c}|{p}"] = v
        js_p.write_text(json.dumps(js, indent=1))
        np.savez_compressed(npz_p, **vals)
        print(name, {c: {p: round(js[name][c][p].get("median", float("nan")), 2) for p in PROPS} for c in CLASSES},
              flush=True)

    if "real" not in js:
        real = load("real")
        seq = np.array([str(k).split("/")[0] for k in real.keys])
        names = sorted(set(seq))
        a_mask = np.isin(seq, names[0::2])
        put("real", footprints(real))
        put("real_half_A", footprints(real, a_mask))
        put("real_half_B", footprints(real, ~a_mask))
        del real
    for name in a.sets.split(","):
        if name in js:
            continue
        put(name, footprints(load(name)))


if __name__ == "__main__":
    main()
