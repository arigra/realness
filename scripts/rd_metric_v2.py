"""Footprint realism metric v2 (docs/notes/rd_metric_v2_prereg.md): footprints measured from the SIGNAL around each
labelled object (not from its label box), per class the WORST property distance to real, then the mean over classes.
CPU only; never val or test. Inputs are the RD-task training samples each detector sees (maps normalised to the real
input's mean/std; a sample = frames t-4..t, its labels at t).

Per labelled object (box [r1, d1, r2, d2], inclusive, in frame t). The box only LOCATES the object:
  window   the box grown by 10 cells on each side (range clipped, Doppler circular)
  floor    the local noise floor: median of the ring = window minus the box grown by 2 (as v1)
  seed     the maximum cell of frame t inside the box
  region   the 8-connected component, inside the window, of cells > floor + 0.5 * (seed - floor) (half the peak's
           height above the local floor) that contains the seed
  (diagnostic, not in the metric: touches_window = the region reaches the window's edge, i.e. it is cut off)
  range_extent    number of distinct range rows in the region (cells)
  doppler_extent  number of distinct Doppler columns in the region (cells)
  peak_snr        max over the region minus floor (input units)
  frame_change    mean over the 4 consecutive frame pairs of t-4..t of the mean |x_k - x_(k-1)| over the region's
                  cells (frame t's region, held fixed), input units

Metric, per set S, class c, property p:  d = W1(S_cp, Real_cp) / W1(A_cp, B_cp)   (A, B: real halves by sequence)
  footprint_v2_class(S, c) = max over the 4 properties of d
  footprint_v2(S)          = mean over the 3 classes of footprint_v2_class

    python scripts/rd_metric_v2.py footprints [--sets a,b]  -> results/rd_metric/footprints_v2_values.npz
    python scripts/rd_metric_v2.py score                    -> results/rd_metric/footprint_v2.json, _vs_truth.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage
from scipy.stats import wasserstein_distance as W1

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_footprints import CLASSES, SETS, load  # noqa: E402
from scripts.rd_metric_v1 import FAMILIES, OTHER, STYLE, correlations, family, rho, truth  # noqa: E402
from src.rd_tasks import N_FRAMES  # noqa: E402

OUT = REPO / "results" / "rd_metric"
VALUES = OUT / "footprints_v2_values.npz"
PROPS = ("range_extent", "doppler_extent", "peak_snr", "frame_change")
RING, GROW, HALF = 10, 2, 0.5
EIGHT = np.ones((3, 3), bool)


def region(frame, r1, d1, r2, d2):
    """(rows, cols, floor, touches_window) of the signal region of one object in one frame; cols are Doppler bins (mod D)."""
    R, D = frame.shape
    rows = np.arange(max(r1 - RING, 0), min(r2 + RING, R - 1) + 1)
    cols = np.arange(d1 - RING, d2 + RING + 1)
    if len(cols) > D:                                   # never for CARRADA-sized boxes; keep the columns unique
        cols = cols[(len(cols) - D) // 2:][:D]
    win = frame[np.ix_(rows, cols % D)]
    inner = ((rows[:, None] >= r1 - GROW) & (rows[:, None] <= r2 + GROW)
             & (cols[None, :] >= d1 - GROW) & (cols[None, :] <= d2 + GROW))
    floor = float(np.median(win[~inner]))
    in_box = ((rows[:, None] >= r1) & (rows[:, None] <= r2) & (cols[None, :] >= d1) & (cols[None, :] <= d2))
    masked = np.where(in_box, win, -np.inf)
    si, sj = np.unravel_index(np.argmax(masked), win.shape)
    above = win > floor + HALF * (win[si, sj] - floor)
    above[si, sj] = True
    lab, _ = ndimage.label(above, structure=EIGHT)
    ii, jj = np.nonzero(lab == lab[si, sj])
    touches = bool(ii.min() == 0 and rows[0] > 0 or ii.max() == len(rows) - 1 and rows[-1] < R - 1
                   or jj.min() == 0 or jj.max() == len(cols) - 1)
    return rows[ii], cols[jj] % D, floor, touches


def footprints(split, mask=None):
    rd, idx, objs = split.rd, np.asarray(split.sample_idx), split.objects
    keep = np.arange(len(idx)) if mask is None else np.nonzero(mask)[0]
    out = {c: {p: [] for p in PROPS + ("touches_window",)} for c in CLASSES}
    for i in keep:
        t, ob = idx[i], np.asarray(objs[i]).reshape(-1, 5)
        frame = rd[t]
        for cls, r1, d1, r2, d2 in ob:
            rr, cc, floor, touches = region(frame, int(r1), int(d1), int(r2), int(d2))
            c = out[CLASSES[cls]]
            c["range_extent"].append(len(np.unique(rr)))
            c["doppler_extent"].append(len(np.unique(cc)))
            c["touches_window"].append(touches)
            c["peak_snr"].append(float(frame[rr, cc].max() - floor))
            seq = rd[t - N_FRAMES + 1:t + 1][:, rr, cc]
            c["frame_change"].append(float(np.abs(np.diff(seq, axis=0)).mean()))
    return {c: {p: np.asarray(v, float) for p, v in d.items()} for c, d in out.items()}


def compute(sets):
    OUT.mkdir(parents=True, exist_ok=True)
    vals = dict(np.load(VALUES)) if VALUES.exists() else {}
    done = {k.split("|")[0] for k in vals}

    def put(name, fp):
        for c, d in fp.items():
            for p, v in d.items():
                vals[f"{name}|{c}|{p}"] = v
        np.savez_compressed(VALUES, **vals)
        print(name, {c: {p: round(float(np.median(v)), 2) if len(v) else None for p, v in d.items()}
                     for c, d in fp.items()}, flush=True)

    if "real" not in done:
        real = load("real")
        seq = np.array([str(k).split("/")[0] for k in real.keys])
        a_mask = np.isin(seq, sorted(set(seq))[0::2])
        put("real", footprints(real))
        put("real_half_A", footprints(real, a_mask))
        put("real_half_B", footprints(real, ~a_mask))
        del real
    for name in sets:
        if name not in done:
            put(name, footprints(load(name)))


def footprint_v2(v, name):
    d = {c: {p: float(W1(v[f"{name}|{c}|{p}"], v[f"real|{c}|{p}"])
                      / W1(v[f"real_half_A|{c}|{p}"], v[f"real_half_B|{c}|{p}"]))
             for p in PROPS if len(v[f"{name}|{c}|{p}"])} for c in CLASSES}
    per_class = {c: max(dc.values()) if dc else float("nan") for c, dc in d.items()}
    return {"footprint_v2": float(np.mean(list(per_class.values()))), "per_class": per_class,
            "worst_property": {c: max(dc, key=dc.get) if dc else None for c, dc in d.items()},
            "components": d, "empty_class": [c for c in CLASSES if not d[c]]}


def score():
    v = dict(np.load(VALUES))
    names = [s for s in SETS if f"{s}|car|peak_snr" in v]
    fp = {s: footprint_v2(v, s) for s in names + ["real_half_B"]}
    denom = {c: {p: float(W1(v[f"real_half_A|{c}|{p}"], v[f"real_half_B|{c}|{p}"])) for p in PROPS} for c in CLASSES}
    rows, pending = {}, []
    for s in names:
        t1 = truth(s, 1)
        r = {"family": family(s), "footprint_v2": fp[s]["footprint_v2"],
             **{f"v2_{c}": fp[s]["per_class"][c] for c in CLASSES}}
        if t1 is None:
            pending.append(s)
            continue
        seeds = [t for t in (truth(s, k) for k in (1, 2, 3)) if t is not None]
        r.update(truth_s1=t1, truth_mean=float(np.mean(seeds)), truth_seeds=len(seeds))
        rp = REPO / "results" / "rd_realism" / f"{s}.json"
        if rp.exists():
            r.update({k: f(json.loads(rp.read_text())) for k, f in OTHER.items()})
        rows[s] = r
    scores = ["footprint_v2"] + [f"v2_{c}" for c in CLASSES]
    common = {s: r for s, r in rows.items() if all(k in r for k in OTHER)}
    out = {"denominators_W1_A_B": denom, "floor_real_half_B": fp["real_half_B"], "sets": rows,
           "no_truth_yet": {s: fp[s] for s in pending}, "footprint_components": fp, "spearman": {}}
    for tkey in ("truth_s1", "truth_mean"):
        out["spearman"][tkey] = {
            f"common sets (n={len(common)})": correlations(common, ["footprint_v2", *OTHER], tkey),
            f"all sets with truth (n={len(rows)})": correlations(rows, scores, tkey)}
    (OUT / "footprint_v2.json").write_text(json.dumps(out, indent=1))

    print("denominators W1(A, B):", json.dumps({c: {p: round(x, 4) for p, x in d.items()} for c, d in denom.items()}))
    f = fp["real_half_B"]
    print(f"floor (real half B vs real): {f['footprint_v2']:.2f}  per class "
          + "  ".join(f"{c} {f['per_class'][c]:.2f}" for c in CLASSES))
    print(f"{'set':20s} {'family':9s} truth_s1  v2      ped(worst)            cyc(worst)            car(worst)")
    for s in sorted(names, key=lambda s: -rows[s]["truth_s1"] if s in rows else 1):
        x = fp[s]
        print(f"{s:20s} {family(s):9s} " + (f"{rows[s]['truth_s1']:.4f}  " if s in rows else "  -     ")
              + f"{x['footprint_v2']:6.2f}  "
              + "  ".join(f"{x['per_class'][c]:6.2f} {x['worst_property'][c]:14s}" for c in CLASSES))
    for tkey, blocks in out["spearman"].items():
        for name, block in blocks.items():
            print(f"\nSpearman rho (p) vs {tkey}, {name}")
            for g, d in block.items():
                print(f"  {g:18s} n={next(iter(d.values()))['n']:2d}  "
                      + "  ".join(f"{k} {x['rho']:+.2f} ({x['p']:.3f})" for k, x in d.items()))

    panels = ["footprint_v2", *[f"v2_{c}" for c in CLASSES]]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, k in zip(axs, panels):
        for fam, (col, mk) in STYLE.items():
            fs = [s for s in rows if rows[s]["family"] == fam]
            ax.scatter([rows[s][k] for s in fs], [rows[s]["truth_s1"] for s in fs], s=46, c=col, marker=mk,
                       edgecolors="white", linewidths=1.0, label=fam, zorder=3)
        r = rho([rows[s][k] for s in rows], [rows[s]["truth_s1"] for s in rows])
        ax.set_title(f"{k}   rho {r['rho']:+.2f} (p {r['p']:.2f}, n {r['n']})", fontsize=10, color="#191919")
        ax.set_xlabel(k + "  (higher = less real)", fontsize=9, color="#666666")
        ax.grid(color="#e6e6e6", linewidth=0.6, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("truth: real-val primary (seed 1)", fontsize=9, color="#666666")
    axs[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Footprint v2 (signal regions, worst property per class) vs truth", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "footprint_v2_vs_truth.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("footprints", "score"))
    ap.add_argument("--sets", default=",".join(SETS))
    a = ap.parse_args()
    compute(a.sets.split(",")) if a.stage == "footprints" else score()
