"""Plot helpers for the simulator tutorials (notebooks/old_simulator.ipynb, notebooks/new_simulator.ipynb).

Maps are [range, Doppler] arrays in dB with the CARRADA orientation: row 0 = nearest range, Doppler bin `zero` =
0 m/s, approaching objects at higher bins. They are drawn in physical units: velocity towards the radar (m/s) on x,
range (m) on y.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def rd(ax, m, title="", r_res=0.2, v_res=0.42, zero=32, boxes=(), points=(), lo=None, hi=None, rmax=None,
       cbar=True, label="dB"):
    """Draw one RD map. boxes: [r1, d1, r2, d2] (inclusive bins); points: (range_bin, doppler_bin) label points.
    lo / hi: colour limits (default: 5th / 99.9th percentile)."""
    m = np.asarray(m, float)
    n_r, n_d = m.shape
    ext = [(-zero - 0.5) * v_res, (n_d - zero - 0.5) * v_res, -0.5 * r_res, (n_r - 0.5) * r_res]
    lo = np.percentile(m, 5) if lo is None else lo
    hi = np.percentile(m, 99.9) if hi is None else hi
    im = ax.imshow(m, origin="lower", aspect="auto", extent=ext, vmin=lo, vmax=hi, cmap="viridis",
                   interpolation="nearest")
    for r1, d1, r2, d2 in boxes:
        ax.add_patch(Rectangle(((d1 - zero - 0.5) * v_res, (r1 - 0.5) * r_res), (d2 - d1 + 1) * v_res,
                               (r2 - r1 + 1) * r_res, fill=False, edgecolor="red", linewidth=1.2))
    for r_bin, d_bin in points:
        ax.plot((d_bin - zero) * v_res, r_bin * r_res, "x", color="red", ms=8, mew=1.8)
    ax.set_xlabel("velocity towards the radar (m/s)")
    ax.set_ylabel("range (m)")
    ax.set_title(title)
    if rmax is not None:
        ax.set_ylim(-0.5 * r_res, rmax)
    if cbar:
        plt.colorbar(im, ax=ax, label=label)
    return im


def top_view(ax, x, y, v=None, title="", lim=None, vmax=None, size=12):
    """Scatterers seen from above, the radar at (0, 0) looking along +y. v: velocity towards the radar (colour)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if v is None:
        ax.scatter(x, y, s=size, c="k")
    else:
        v = np.asarray(v, float)
        vmax = float(np.abs(v).max()) + 1e-6 if vmax is None else vmax
        sc = ax.scatter(x, y, s=size, c=v, cmap="coolwarm_r", vmin=-vmax, vmax=vmax)
        plt.colorbar(sc, ax=ax, label="velocity towards the radar (m/s)")
    ax.plot(0, 0, marker="^", color="k", ms=10)
    ax.set_aspect("equal")
    ax.set_xlabel("x, to the right (m)")
    ax.set_ylabel("y, ahead (m)")
    ax.set_title(title)
    if lim is not None:
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
