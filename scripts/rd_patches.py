"""Average RD patch around each labelled object, per class: REAL CARRADA train vs coherent vs tuned (and any other
set given). CPU only; training samples only (never val or test); maps in the RD-task input units (normalised to the
real input's mean/std), frame t of each sample.

Alignment uses the SIGNAL, not the box: the label box only locates the object; the patch is centred on the maximum
cell of frame t inside the box (the peak). Per object:
  patch    31 range x 21 Doppler cells around the peak (Doppler circular; objects whose patch leaves the range
           axis are skipped and counted)
  floor    median of the ring around the box (box grown by 10 minus box grown by 2), as in rd_metric_v2
  shape    (patch - floor) / (peak - floor): 1 at the peak, 0 at the local floor
Reported per class and set: the mean shape patch, the mean range profile (Doppler offset 0 column) and the mean
Doppler profile (range offset 0 row), the median peak height above the floor, and n.

    python scripts/rd_patches.py [--sets coherent,tuned]  -> results/rd_patches/<class>.png, patches.npz, summary.json
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_footprints import CLASSES, load  # noqa: E402

OUT = REPO / "results" / "rd_patches"
HR, HD = 15, 10                                         # half sizes: 31 range x 21 Doppler
RING, GROW = 10, 2
COLORS = {"real": "#191919", "coherent": "#257de0", "tuned": "#f47230"}


def patches(split):
    """{class: (shapes [n, 31, 21], peak heights [n], skipped)}"""
    rd, idx = split.rd, np.asarray(split.sample_idx)
    R, D = rd.shape[1:]
    out = {c: ([], [], 0) for c in CLASSES}
    for i, t in enumerate(idx):
        frame = rd[t]
        for cls, r1, d1, r2, d2 in np.asarray(split.objects[i]).reshape(-1, 5).astype(int):
            box = frame[r1:r2 + 1][:, np.arange(d1, d2 + 1) % D]
            pi, pj = np.unravel_index(np.argmax(box), box.shape)
            pr, pd = r1 + pi, (d1 + pj) % D
            shapes, peaks, skipped = out[CLASSES[cls]]
            if pr - HR < 0 or pr + HR >= R:
                out[CLASSES[cls]] = (shapes, peaks, skipped + 1)
                continue
            rows = np.arange(max(r1 - RING, 0), min(r2 + RING, R - 1) + 1)
            cols = np.arange(d1 - RING, d2 + RING + 1)
            win = frame[np.ix_(rows, cols % D)]
            inner = ((rows[:, None] >= r1 - GROW) & (rows[:, None] <= r2 + GROW)
                     & (cols[None, :] >= d1 - GROW) & (cols[None, :] <= d2 + GROW))
            floor = float(np.median(win[~inner]))
            peak = float(frame[pr, pd]) - floor
            p = frame[pr - HR:pr + HR + 1][:, np.arange(pd - HD, pd + HD + 1) % D]
            shapes.append((p - floor) / peak)
            peaks.append(peak)
    return {c: (np.asarray(s), np.asarray(p), k) for c, (s, p, k) in out.items()}


def figure(c, res, path):
    names = list(res)
    fig = plt.figure(figsize=(5.0 * len(names), 9.0))
    gs = fig.add_gridspec(2, len(names) * 2, height_ratios=(1.25, 1), wspace=0.9, hspace=0.35)
    ext = [-HD - 0.5, HD + 0.5, -HR - 0.5, HR + 0.5]
    for k, n in enumerate(names):
        s, p, skipped = res[n][c]
        ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2])
        im = ax.imshow(s.mean(0), origin="lower", extent=ext, aspect="auto", cmap="viridis", vmin=-0.1, vmax=1)
        ax.contour(np.arange(-HD, HD + 1), np.arange(-HR, HR + 1), s.mean(0), levels=[0.5], colors="white",
                   linewidths=1)
        ax.set_title(f"{n}\nn={len(s)}, median peak {np.median(p):.2f} above floor", fontsize=10)
        ax.set_xlabel("Doppler offset (cells)")
        ax.set_ylabel("range offset (cells)")
        fig.colorbar(im, ax=ax, shrink=0.85, label="(x - floor) / (peak - floor)" if k == len(names) - 1 else None)
    axr = fig.add_subplot(gs[1, :len(names)])
    axd = fig.add_subplot(gs[1, len(names):])
    for n in names:
        s = res[n][c][0].mean(0)
        col = COLORS.get(n, None)
        axr.plot(np.arange(-HR, HR + 1), s[:, HD], lw=2, color=col, label=n)
        axd.plot(np.arange(-HD, HD + 1), s[HR, :], lw=2, color=col, label=n)
    for ax, lab in ((axr, "range offset (cells)"), (axd, "Doppler offset (cells)")):
        ax.axhline(0.5, color="#999999", lw=0.8, ls="--")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xlabel(lab)
        ax.grid(color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axr.set_title("mean range profile through the peak\n(dashed: half height)", fontsize=10)
    axd.set_title("mean Doppler profile through the peak", fontsize=10)
    axr.set_ylabel("(x - floor) / (peak - floor)")
    axr.legend(frameon=False)
    fig.suptitle(f"{c}: average RD patch around the signal peak, real train vs simulators", fontsize=12)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def width(profile):
    """Cells at or above half height, contiguous around the centre."""
    m = len(profile) // 2
    lo = m
    while lo > 0 and profile[lo - 1] >= 0.5:
        lo -= 1
    hi = m
    while hi < len(profile) - 1 and profile[hi + 1] >= 0.5:
        hi += 1
    return hi - lo + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="coherent,tuned")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {n: patches(load(n)) for n in ["real"] + a.sets.split(",")}
    summary = {c: {n: {"n": len(res[n][c][0]), "skipped_at_range_edge": res[n][c][2],
                       "median_peak_above_floor": float(np.median(res[n][c][1])),
                       "half_height_range_cells": width(res[n][c][0].mean(0)[:, HD]),
                       "half_height_doppler_cells": width(res[n][c][0].mean(0)[HR, :])} for n in res}
               for c in CLASSES}
    np.savez_compressed(OUT / "patches.npz", **{f"{n}|{c}": res[n][c][0].mean(0) for n in res for c in CLASSES})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for c in CLASSES:
        figure(c, res, OUT / f"{c}.png")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
