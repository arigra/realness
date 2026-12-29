"""Plot helpers for notebooks/carrada_simulators.ipynb (the notebook holds the simulator code and
the explanations)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import load
from src.figures import Table

SIMS = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations")
REAL = "data/carrada_seq_n50"
R_RES, V_RES, ZERO = 0.2, 0.42, 32                      # m per range bin, m/s per Doppler bin


# ------------------------------------------------------------------ drawing

def show(ax, m, title="", labels=(), lo=None, hi=None, ylim=None):
    """An RD map in dB with physical axes: range (m) up, radial velocity (m/s, + = approaching) across."""
    m = np.asarray(m, dtype=np.float32)
    lo = np.percentile(m, 5) if lo is None else lo
    hi = np.percentile(m, 99.5) if hi is None else hi
    ext = [(-ZERO - 0.5) * V_RES, (m.shape[1] - ZERO - 0.5) * V_RES, -0.5 * R_RES, (m.shape[0] - 0.5) * R_RES]
    ax.imshow(m, origin="lower", aspect="auto", cmap="viridis", vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
    for r, d in labels:
        ax.plot((d - ZERO) * V_RES, r * R_RES, "o", mfc="none", mec="red", ms=10, mew=1.5)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_xlabel("radial velocity (m/s)")
    ax.set_ylabel("range (m)")


def frame_labels(item, t=0):
    return item["traj"][item["present"][:, t], t].tolist()


def show_frames(out, frames=(0, 3, 7), title=""):
    """Frames of a simulator's gen_sequence() output, with its labels."""
    fig, axs = plt.subplots(1, len(frames), figsize=(3.6 * len(frames), 4.2))
    for ax, t in zip(axs, frames):
        show(ax, out["x"][t], f"{title} frame {t}", [(l["range_bin"], l["doppler_bin"]) for l in out["labels"][t]])
    fig.tight_layout()


def show_points(clouds):
    """Scatterers seen from above, coloured by their velocity towards the radar.
    clouds: {title: (x, y, v_towards_radar)}; the radar is at (0, 0) looking along +y."""
    fig, axs = plt.subplots(1, len(clouds), figsize=(3.6 * len(clouds), 3.4))
    for ax, (title, (x, y, v)) in zip(np.atleast_1d(axs), clouds.items()):
        p = ax.scatter(x, y, c=v, cmap="coolwarm", s=18, vmin=-8, vmax=8)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.colorbar(p, ax=axs, label="velocity towards radar (m/s)", shrink=0.8)


def curves(x, ys, xlabel, ylabel, title=""):
    """Line plot of {name: y} against x."""
    fig, ax = plt.subplots(figsize=(6, 3))
    for name, y in ys.items():
        ax.plot(x, y, label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


# ------------------------------------------------------------------ section 5: the three datasets side by side

def plot_datasets(n=3, every=7):
    """Real, old spec, old tuned (best) and new maps side by side; n examples each."""
    srcs = {"real": REAL, "old spec": SIMS / "older/carrada/spec", "old tuned": SIMS / "older/carrada/tuned_best", "new": SIMS / "current/carrada/coherent"}
    fig, axs = plt.subplots(n, 4, figsize=(13, 3.6 * n))
    for c, (name, path) in enumerate(srcs.items()):
        pool = load(path, "train", limit=every * n + 20)
        picks = [it for it in pool if bool(it["present"][:, 0].any())][::every][:n]
        for r, it in enumerate(picks):
            show(axs[r, c], it["x"][0].float(), name if r == 0 else "", frame_labels(it))
    fig.tight_layout()


# ------------------------------------------------------------------ section 6: results

def results():
    """AP@2 of a detector trained only on each simulator, scored on real data (3 seeds)."""
    sim2 = json.loads(Path("results/sim2_carrada_runs.json").read_text())
    new = json.loads(Path("results/coherent_carrada_runs.json").read_text())
    real = json.loads(Path("results/reference_real_carrada_runs.json").read_text())
    mean = lambda d: float(np.mean([r["ap2"] for r in d.values()]))
    rows = [("old spec", mean(sim2["val"]["only"]["clean"]), mean(sim2["runs"]["only"]["clean"])),
            ("old tuned (best)", mean(sim2["val"]["only"]["all-contrast"]), mean(sim2["runs"]["only"]["all-contrast"])),
            ("new", mean(new["val"]["only"]["coherent"]), mean(new["runs"]["only"]["coherent"]))]
    real_runs = real["runs"]["real"]["clean"] if "real" in real["runs"] else None
    if real_runs:
        rows.append(("50 real sequences (reference)", "", mean(real_runs)))
    return Table(["trained on", "real val AP@2", "real test AP@2"], rows)


# ------------------------------------------------------------------ teaching figures
# Each takes the notebook's own classes / functions, so the figure shows that code at work.

import dataclasses
import math

DB = lambda p: 10 * torch.log10(torch.as_tensor(p).clamp_min(1e-12))


def _vres(spec):
    return getattr(spec, "velocity_res_ms", None) or spec.velocity_res_mps


def _zero(spec):
    return getattr(spec, "zero_doppler", None) or spec.zero_doppler_bin


def _placed_old(sim, cls, speed=5.0, towards_only=False):
    """An old-simulator object 15 m ahead (as in 1.2); towards_only: straight at the radar."""
    o = sim._object(cls, 0)
    vx, vy = (0.0, -speed) if towards_only else (-3.0 * speed / 5, -4.0 * speed / 5)
    o.update(x0=0.0, y0=15.0, vx=vx, vy=vy, speed=speed)
    if cls == 3:
        o["car"] = sim._car_outline(math.atan2(vx, vy))
    return o


NEW_KINDS = {"car": (3, "vehicle", (10.0, 0.0), (4.5, 1.8, 1.5)),
             "pedestrian": (1, "pedestrian", (-4.0, 0.0), (0.5, 0.5, 1.8)),
             "cyclist": (2, "bicycle", (2.0, 0.0), (1.7, 0.6, 1.8))}


def _placed_new(sim, name, speed=5.0, towards_only=False):
    """A new-simulator object 15 m ahead (as in 3.3)."""
    cls, model, rcs, size = NEW_KINDS[name]
    o = sim._make_object(0, name, cls, model, (speed, speed), rcs, size)
    o.x0, o.y0 = 0.0, 15.0
    o.heading_rad = math.pi if towards_only else math.atan2(-3.0, -4.0)
    return o


def _radar(ax, half_beam_deg=60, reach=50):
    ax.plot(0, 0, "k^", ms=10)
    for s in (-1, 1):
        a = math.radians(s * half_beam_deg)
        ax.plot([0, reach * math.sin(a)], [0, reach * math.cos(a)], "k:", lw=0.8)


# ---- 1.1

def db_vs_linear(power_db, spec):
    """The same echo-strength curve in linear power and in dB."""
    r = torch.linspace(2, 50, 400)
    p = power_db(torch.tensor(10.0), r, spec)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.3))
    axs[0].plot(r, 10 ** (p / 10))
    axs[0].set(title="car echo, LINEAR power: one spike, the rest looks like 0", xlabel="range (m)",
               ylabel="SNR (power ratio)")
    axs[1].plot(r, p)
    for r0 in (10.0, 20.0, 40.0):
        v = float(power_db(torch.tensor(10.0), torch.tensor(r0), spec))
        axs[1].plot(r0, v, "o", c="C3")
        axs[1].annotate(f"{v:.0f} dB at {r0:.0f} m", (r0, v), textcoords="offset points", xytext=(5, 6), fontsize=8)
    axs[1].set(title="same in dB: 2x the range = -12 dB (1/r^4)", xlabel="range (m)", ylabel="SNR (dB)")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()


# ---- 1.2

def radial_velocity(speed=5.0, pos=(6.0, 14.0)):
    """The radar only sees the part of the motion along the line of sight."""
    x0, y0 = pos
    los = np.array([x0, y0]) / math.hypot(x0, y0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    _radar(ax, reach=20)
    ax.plot([0, x0], [0, y0], "k--", lw=0.8)
    cmap = plt.get_cmap("coolwarm")
    for deg in range(0, 360, 45):
        d = np.array([math.sin(math.radians(deg)), math.cos(math.radians(deg))])
        v_app = -speed * float(d @ los)
        ax.arrow(x0, y0, 3 * d[0], 3 * d[1], width=0.12, color=cmap((v_app / speed + 1) / 2), length_includes_head=True)
        ax.text(x0 + 3.9 * d[0], y0 + 3.9 * d[1], f"{v_app:+.1f}", ha="center", va="center", fontsize=8)
    ax.set(xlim=(-4, 14), ylim=(-1, 20), aspect="equal", xlabel="x (m)", ylabel="y (m)",
           title=f"same speed ({speed:g} m/s), 8 directions:\nnumber = velocity the radar sees (m/s)")
    ax = axs[1]
    phi = np.linspace(0, 360, 361)
    ax.plot(phi, speed * np.cos(np.radians(phi)))
    for deg, txt in ((0, "straight at\nthe radar"), (90, "crossing"), (180, "straight\naway")):
        ax.plot(deg, speed * math.cos(math.radians(deg)), "o", c="C3")
        ax.annotate(txt, (deg, speed * math.cos(math.radians(deg))), textcoords="offset points", xytext=(6, -4), fontsize=8)
    ax.axhline(0, c="k", lw=0.6)
    ax.set(xlabel="angle between motion and 'towards the radar' (deg)", ylabel="velocity on the map (m/s)",
           title="map velocity = speed x cos(angle)", xticks=range(0, 361, 45))
    ax.grid(alpha=0.3)
    fig.tight_layout()


def wraparound(spec, speeds=(("pedestrian", 0.5, 2.0), ("cyclist", 3.0, 7.0), ("car", 3.0, 10.0))):
    """Velocities past v_max land on the other side of the map."""
    res, zero, n = _vres(spec), _zero(spec), spec.n_doppler
    vmax = zero * res
    v = np.linspace(-30, 30, 3001)
    shown = (np.mod(zero + v / res, n) - zero) * res
    shown[np.abs(np.diff(shown, prepend=shown[0])) > 1] = np.nan
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(v, shown, label="where it lands on the map")
    ax.plot(v, v, "k:", lw=0.8, label="true velocity")
    ax.axvspan(-vmax, vmax, color="g", alpha=0.08, label=f"measurable: +/-{vmax:.1f} m/s")
    for i, (name, lo, hi) in enumerate(speeds):
        ax.plot([lo, hi], [-26 + 2.5 * i] * 2, lw=5, solid_capstyle="butt", label=f"{name} speeds")
    ax.plot(20, 20 - 2 * vmax, "o", c="C3")
    ax.annotate(f"20 m/s shows as {20 - 2 * vmax:.1f}", (20, 20 - 2 * vmax), textcoords="offset points", xytext=(-40, 10), fontsize=8)
    ax.set(xlabel="true velocity towards the radar (m/s)", ylabel="velocity on the map (m/s)",
           title="the map's velocity axis wraps around", ylim=(-30, 20))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")


def car_faces(old_cls, seed=1):
    """Which outline points of the old car reflect, for four headings."""
    sim = old_cls(generator=torch.Generator().manual_seed(seed))
    cases = ((180, "coming at the radar"), (135, "coming, at an angle"), (90, "crossing"), (0, "driving away"))
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax, (deg, txt) in zip(axs, cases):
        h = math.radians(deg)
        o = sim._object(3, 0)
        o.update(x0=0.0, y0=15.0, vx=5 * math.sin(h), vy=5 * math.cos(h), speed=5.0)
        o["car"] = sim._car_outline(h)
        car = o["car"]
        ax.plot(car["ox"], 15 + car["oy"], ".", c="0.8", ms=5)
        px, py, _, rcs = sim._returns(o, 0.0)
        sc = ax.scatter(px, py, c=rcs, cmap="magma", vmin=-15, vmax=5, s=22)
        ax.arrow(0, 15, 1.8 * math.sin(h), 1.8 * math.cos(h), width=0.08, color="C0")
        ax.annotate("radar", (0, 11.6), (0, 12.6), ha="center", fontsize=8, arrowprops=dict(arrowstyle="->"))
        tot = float(DB((10 ** (rcs / 10)).sum()))
        ax.set(xlim=(-4, 4), ylim=(11.5, 18.5), aspect="equal",
               xlabel="x (m)")
        ax.set_title(f"{txt}\n{len(rcs)}/{len(car['ox'])} points lit, total {tot:.1f} dBsm", fontsize=9)
    fig.colorbar(sc, ax=axs, label="RCS per point (dBsm)", shrink=0.8)


def _spectrogram(axs, fn, objects, spec, title, t_max=2.0, dt=0.01):
    res, zero = _vres(spec), _zero(spec)
    vmax = zero * res
    ts = torch.arange(0, t_max, dt)
    for ax, (name, (o, body_v)) in zip(axs, objects.items()):
        img = torch.zeros(len(ts), spec.n_doppler)
        for i, t in enumerate(ts.tolist()):
            v, rcs = fn(o, t)
            col = torch.remainder(torch.round(zero + v / res), spec.n_doppler).long()
            img[i].index_add_(0, col, 10 ** (torch.as_tensor(rcs).float() / 10))
        ax.imshow(DB(img), origin="lower", aspect="auto", cmap="magma", vmin=float(DB(img).max()) - 30,
                  extent=[-vmax - res / 2, vmax - res / 2, 0, t_max], interpolation="nearest")
        ax.axvline(body_v, c="c", ls="--", lw=1)
        ax.set(title=f"{title} {name}: body at {body_v:g} m/s (dashed)", xlabel="velocity towards radar (m/s)",
               ylabel="time (s)")


def micro_doppler_old(old_cls, seed=1):
    """Time x velocity of each scatterer's power: the limbs and wheels around the body line."""
    sim = old_cls(generator=torch.Generator().manual_seed(seed))
    objs = {"pedestrian": (_placed_old(sim, 1, 1.5, True), 1.5), "cyclist": (_placed_old(sim, 2, 5.0, True), 5.0)}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    _spectrogram(axs, lambda o, t: sim._returns(o, t)[2:], objs, sim.spec, "old")
    fig.tight_layout()


# ---- 1.3

def pipeline(old_cls, cases=((2.0, 1.0), (6.0, 5.0))):
    """One scatterer through _render: raw 2-D tone -> window -> FFT -> dot on the map."""
    sim = old_cls(generator=torch.Generator().manual_seed(0))
    spec = sim.spec
    res, zero = _vres(spec), _zero(spec)
    fig, axs = plt.subplots(len(cases), 4, figsize=(14, 3.6 * len(cases)))
    for row, (r, v) in zip(axs, cases):
        rt = torch.exp(2j * math.pi * sim.n_idx * (r / spec.range_res_m) / spec.n_range)
        dt = torch.exp(2j * math.pi * (v / res) * sim.k_idx / spec.n_doppler)
        raw = torch.outer(rt, dt)
        win = torch.outer(sim.win_r, sim.win_d)
        m = torch.roll(DB(torch.fft.fft2(raw * win).abs() ** 2 / float(win.sum()) ** 2), zero, dims=1)
        kw = dict(origin="lower", aspect="auto", cmap="RdBu", interpolation="nearest")
        row[0].imshow(raw.real, vmin=-1, vmax=1, **kw)
        row[0].set(title=f"raw echo (real part): {r:g} m, {v:g} m/s", xlabel="chirp (slow time)",
                   ylabel="sample in a chirp (fast time)")
        row[1].imshow((raw * win).real, vmin=-1, vmax=1, **kw)
        row[1].set(title="x window: edges faded to 0", xlabel="chirp (slow time)")
        show(row[2], m, "2-D FFT: one dot = (range, velocity)", lo=-80, hi=0)
        row[2].plot(v, r, "+", c="r", ms=14)
        show(row[3], m, "zoom: the dot and its skirts", lo=-80, hi=0, ylim=(r - 2, r + 2))
        row[3].set_xlim(v - 4, v + 4)
    fig.tight_layout()


def windows_compare(window, b=10.4, n=64):
    """Window shapes, and what each does to one tone after the FFT."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.3))
    k = torch.arange(n)
    for kind in ("none", "hann", "hamming"):
        w = window(n, kind)
        axs[0].plot(k, w, label=kind)
        spec = torch.fft.fft(torch.exp(2j * math.pi * b * k / n) * w) / w.sum()
        axs[1].plot(k, DB(spec.abs() ** 2), ".-", ms=3, label=kind)
    axs[0].set(title="the windows (multiplied into the data)", xlabel="sample")
    axs[1].set(title=f"a tone at bin {b}: none = narrow peak, high skirts;\nHann/Hamming = wider peak, low skirts",
               xlabel="FFT output bin", ylabel="power (dB)", ylim=(-90, 5))
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()


def beam_losses(spec, sc, power_db):
    """The two beam losses in _render, and where a car is visible."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    r = torch.linspace(0.3, 50, 300)
    dep = torch.rad2deg(torch.atan2(torch.tensor(sc.radar_height_m), r))
    axs[0].plot(r, -24.0 * (dep / sc.elevation_beam_deg) ** 2)
    axs[0].set(title="elevation loss: ground close to the radar\nis far below the beam", xlabel="range (m)", ylabel="dB")
    az = torch.linspace(-89, 89, 300)
    axs[1].plot(az, 10 * sc.azimuth_pattern_power * torch.log10(torch.cos(torch.deg2rad(az))))
    axs[1].set(title="azimuth loss: cos^2", xlabel="azimuth (deg)", ylabel="dB", ylim=(-30, 1))
    for ax in axs[:2]:
        ax.grid(alpha=0.3)
    x, y = torch.meshgrid(torch.linspace(-45, 45, 361), torch.linspace(0.2, spec.max_range_m, 256), indexing="xy")
    rr, aa = torch.sqrt(x ** 2 + y ** 2), torch.atan2(x, y)
    dd = torch.rad2deg(torch.atan2(torch.tensor(sc.radar_height_m), rr))
    snr = (power_db(torch.tensor(10.0), rr, spec) - 24.0 * (dd / sc.elevation_beam_deg) ** 2
           + 10 * sc.azimuth_pattern_power * torch.log10(torch.cos(aa).abs().clamp(min=1e-3)))
    snr[(rr > spec.max_range_m)] = float("nan")
    im = axs[2].imshow(snr, origin="lower", extent=[-45, 45, 0.2, spec.max_range_m], cmap="viridis", vmin=0, vmax=60, aspect="equal")
    cs = axs[2].contour(x, y, snr, levels=[10, 20, 30], colors="w", linewidths=0.8)
    axs[2].clabel(cs, fmt="%d dB", fontsize=7)
    _radar(axs[2])
    axs[2].set(title="a car's SNR (dB) at each spot, seen from above", xlabel="x (m)", ylabel="y (m)")
    fig.colorbar(im, ax=axs[2], shrink=0.8)
    fig.tight_layout()


def noise_demo(old_cls, seed=1):
    """Noise alone, the car alone, both, and the noise's spread."""
    sim = old_cls(generator=torch.Generator().manual_seed(seed))
    car = _placed_old(sim, 3)
    sig, noise = sim._render(*sim._returns(car, 0.1)), sim._noise()
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, m, t in zip(axs, (noise, sig, sig + noise), ("noise only", "car only (no noise)", "car + noise")):
        show(ax, DB(m), t, lo=0, hi=40, ylim=(8, 22))
    nd = DB(noise).flatten()
    axs[3].hist(nd, bins=80, color="0.5")
    axs[3].axvline(float(DB(noise.mean())), c="r", label=f"mean power = {float(DB(noise.mean())):.1f} dB (8 channels x 1)")
    axs[3].set(title="noise cells (dB): wide spread,\nso single cells flicker", xlabel="dB", ylabel="cells")
    axs[3].legend(fontsize=7)
    fig.tight_layout()


# ---- 1.4

def linear_vs_db(out, t=0):
    m = torch.as_tensor(out["x"][t]).float()
    labels = [(l["range_bin"], l["doppler_bin"]) for l in out["labels"][t]]
    fig, axs = plt.subplots(1, 2, figsize=(8, 4.2))
    lin = 10 ** (m / 10)
    show(axs[0], lin, "linear power: only the brightest cells show", labels, lo=0, hi=float(lin.max()))
    show(axs[1], m, "dB: weak and strong at once", labels)
    fig.tight_layout()


def static_scene(old_cls, seed=3):
    """The static scene alone: ground points + poles, all at zero velocity."""
    sim = old_cls(generator=torch.Generator().manual_seed(seed))
    gx, gy, grcs = sim._static()
    n_ground = sim.sc.ground_scatterers
    m = DB(sim._render(gx, gy, torch.zeros_like(gx), grcs) + sim._noise())
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    sc = axs[0].scatter(gx[:n_ground], gy[:n_ground], c=grcs[:n_ground], s=3, cmap="Greys", vmin=-40, vmax=-5)
    axs[0].scatter(gx[n_ground:], gy[n_ground:], c="r", s=40, marker="s", label="poles")
    _radar(axs[0])
    axs[0].set(aspect="equal", xlim=(-32, 32), ylim=(0, 52), xlabel="x (m)", ylabel="y (m)",
               title=f"{n_ground} ground points (grey) + {len(gx) - n_ground} pole(s), from above")
    axs[0].legend(fontsize=8, loc="upper right")
    show(axs[1], m, "its map: everything at 0 m/s -> one vertical line")
    fig.tight_layout()


def scene_to_map(old_cls, seed=5):
    """One frame: the scene from above, its map with labels, and a zoom on one object."""
    sim = old_cls(generator=torch.Generator().manual_seed(seed))
    sim.sc = dataclasses.replace(sim.sc, p_empty=0.0)
    for _ in range(100):
        objs = sim._objects()
        rets = [sim._returns(o, 0.0) for o in objs]
        if len(objs) == 2 and all(r is not None and float(torch.sqrt(r[0] ** 2 + r[1] ** 2).max()) < 45 and
                                  float(torch.atan2(r[0], r[1]).abs().max()) < 1.2 for r in rets):
            break
    gx, gy, grcs = sim._static()
    xs, ys = torch.cat([gx] + [r[0] for r in rets]), torch.cat([gy] + [r[1] for r in rets])
    vs = torch.cat([torch.zeros_like(gx)] + [r[2] for r in rets])
    rs = torch.cat([grcs] + [r[3] for r in rets])
    m = DB(sim._render(xs, ys, vs, rs) + sim._noise())
    names = {1: "pedestrian", 2: "cyclist", 3: "car"}
    res, zero = _vres(sim.spec), _zero(sim.spec)
    labels = [sim._label(o, 0.0, *r) for o, r in zip(objs, rets)]
    zoom = max(range(len(objs)), key=lambda i: objs[i]["cls"])          # the car if there is one
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    axs[0].scatter(gx, gy, s=1, c="0.75")
    _radar(axs[0])
    for i, (o, (px, py, v, rcs)) in enumerate(zip(objs, rets)):
        axs[0].scatter(px, py, s=10, c=f"C{i}")
        cx, cy = float(px.mean()), float(py.mean())
        axs[0].arrow(cx, cy, o["vx"], o["vy"], width=0.25, color=f"C{i}")
        axs[0].text(cx + 1, cy + 1, f"{i}: {names[o['cls']]}", color=f"C{i}", fontsize=9, weight="bold")
    axs[0].set(aspect="equal", xlim=(-32, 32), ylim=(0, 52), xlabel="x (m)", ylabel="y (m)",
               title="the scene from above (arrow = 1 s of motion)")
    show(axs[1], m, "its range-Doppler map + labels")
    for i, (rc, vc) in enumerate(labels):
        axs[1].plot(vc, rc, "o", mfc="none", mec=f"C{i}", ms=14, mew=2)
        axs[1].text(vc + 0.8, rc + 0.8, str(i), color="w", fontsize=10, weight="bold")
    px, py, v, rcs = rets[zoom]
    rr = torch.sqrt(px ** 2 + py ** 2)
    rc, vc = labels[zoom]
    show(axs[2], m, f"zoom on {zoom} ({names[objs[zoom]['cls']]}): dots = its scatterers,\nring = its label",
         ylim=(rc - 3, rc + 3))
    axs[2].set_xlim(vc - 4, vc + 4)
    axs[2].scatter(v, rr, s=4 + 3 * (rcs - rcs.min()), c="w", edgecolors="k", linewidths=0.4)
    axs[2].plot(vc, rc, "o", mfc="none", mec="r", ms=16, mew=2)
    fig.tight_layout()


# ---- 2

def switches_cumulative(seed=10_000_001, steps=("processing", "range_gain", "clutter_profile", "label", "scenes")):
    """Frame 0 of the same seed as the five switches are turned on one by one."""
    from src.tuned import simulator, table
    tb = table("carrada")
    on = []
    fig, axs = plt.subplots(2, len(steps) + 1, figsize=(3.1 * (len(steps) + 1), 7.2))
    for c, step in enumerate((None,) + tuple(steps)):
        if step:
            on.append(step)
        out = simulator("carrada", tuple(on), torch.Generator().manual_seed(seed), tables=tb).gen_sequence()
        labels = [(l["range_bin"], l["doppler_bin"]) for l in out["labels"][0]]
        title = "old (no switch)" if step is None else f"+ {step}"
        show(axs[0, c], out["x"][0], title, labels, lo=0, hi=45)
        show(axs[1, c], out["x"][0], "zoom: near range, 0 m/s", labels, lo=0, hi=45, ylim=(0, 12))
        axs[1, c].set_xlim(-4, 4)
    fig.tight_layout()


# ---- 3

def car_rcs_by_angle(old_cls, new_cls, object_cloud):
    """A car's total RCS as it turns: old (fixed) vs new (depends on the viewing angle)."""
    so = old_cls(generator=torch.Generator().manual_seed(1))
    sn = new_cls(seed=0)
    oo, on = _placed_old(so, 3), _placed_new(sn, "car")
    scint = so._car_outline(0.0)["scint"]
    aspect = np.arange(0, 361, 2)
    old_t, new_t = [], []
    for a in aspect:
        h = math.pi + math.radians(a)                        # aspect 0 = nose at the radar
        oo["car"] = so._car_outline(h)
        oo["car"]["scint"] = scint
        oo.update(vx=5 * math.sin(h), vy=5 * math.cos(h))
        old_t.append(float(DB((10 ** (so._returns(oo, 0.0)[3] / 10)).sum())))
        on.heading_rad = h
        new_t.append(float(DB((10 ** (object_cloud(on, 0.0).rcs_dbsm / 10)).sum())))
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="polar")
    ax.plot(np.radians(aspect), old_t, label="old: always ~10 dBsm")
    ax.plot(np.radians(aspect), new_t, label="new: depends on the angle")
    ax.set_theta_zero_location("N")
    ax.set_rlim(-5, 14)
    ax.set_xticks(np.radians([0, 90, 180, 270]), ["nose", "side", "tail", "side"])
    ax.set_title("car's total RCS (dBsm) by viewing angle")
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.25, -0.1))


def micro_doppler_new(new_cls, object_cloud, ego_cls):
    sim = new_cls(seed=0)
    objs = {"pedestrian": (_placed_new(sim, "pedestrian", 1.5, True), 1.5),
            "cyclist": (_placed_new(sim, "cyclist", 5.0, True), 5.0)}

    def fn(o, t):
        c = object_cloud(o, t)
        return sim.renderer._transform(c, ego_cls())[3], c.rcs_dbsm

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    _spectrogram(axs, fn, objs, sim.spec, "new")
    fig.tight_layout()


def coherence(old_cls, new_cls, renderer_cls, frames=8, cells=((5.0, "C0"), (12.0, "C1"), (25.0, "C2"))):
    """The static scene over 8 frames, no noise: old redraws the speckle, new keeps it."""
    so = old_cls(generator=torch.Generator().manual_seed(3))
    gx, gy, grcs = so._static()
    old = [DB(so._render(gx, gy, torch.zeros_like(gx), grcs)) for _ in range(frames)]
    sn = new_cls(seed=3)
    static = sn._static()
    rend = renderer_cls(sn.spec, sn.rnd.g, thermal_power=0.0)
    new = [rend.render(static) for _ in range(frames)]
    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    for row, (name, maps, spec) in zip(axs, (("old", old, so.spec), ("new", new, sn.spec))):
        zero = _zero(spec)
        for c in range(2):
            show(row[c], maps[c], f"{name}: frame {c}, no noise", lo=-30, hi=20, ylim=(0, 30))
            row[c].set_xlim(-3, 3)
        for r_m, col in cells:
            rb = int(round(r_m / spec.range_res_m))
            row[2].plot([float(m[rb, zero]) for m in maps], "o-", c=col, label=f"cell at {r_m:g} m, 0 m/s")
        row[2].set(title=f"{name}: the same 3 cells, frame by frame", xlabel="frame", ylabel="dB")
        row[2].grid(alpha=0.3)
        row[2].legend(fontsize=7)
    fig.tight_layout()


def noise_correlation(old_cls, new_cls, lags=6):
    """Noise-only maps: old cells are independent, new neighbours are correlated (windows)."""
    so = old_cls(generator=torch.Generator().manual_seed(1))
    sn = new_cls(seed=1)
    maps = {"old": so._noise(), "new": sn.renderer._adc_noise(1.0).abs().square().sum(0)}
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (name, p) in zip(axs[:2], maps.items()):
        ax.imshow(DB(p[100:140, 12:52]), origin="lower", cmap="viridis", interpolation="nearest")
        ax.set(title=f"{name} noise (40 x 40 cells)", xlabel="velocity bin", ylabel="range bin")
    for ax, dim, axis_name in ((axs[2], 1, "velocity"), (axs[3], 0, "range")):
        for name, p in maps.items():
            z = p - p.mean()
            ac = [1.0] + [float((z * torch.roll(z, k, dims=dim)).mean() / z.var()) for k in range(1, lags + 1)]
            ax.plot(range(lags + 1), ac, "o-", label=name)
        ax.set(title=f"correlation with the cell k bins away\n(along {axis_name})", xlabel="k (bins)", ylim=(-0.1, 1.05))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()


# ---- 4

def same_object_three(old_cls, tuned_fn, new_cls, object_cloud):
    """The same car and pedestrian, 15 m ahead, through old, tuned and new rendering."""
    so, st, sn = old_cls(generator=torch.Generator().manual_seed(1)), tuned_fn(1), new_cls(seed=0)
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for row, (name, cls, v) in zip(axs, (("car", 3, 5.0), ("pedestrian", 1, 1.5))):
        o = _placed_old(so, cls, v)
        mo = DB(so._render(*so._returns(o, 0.1)) + so._noise())
        o = _placed_old(st, cls, v)
        mt = DB(st._render(*st._returns(o, 0.1)) + st._noise()) + st.range_gain_db[:, None]
        mn = sn.renderer.render(object_cloud(_placed_new(sn, name, v), 0.1))
        for ax, m, t in zip(row, (mo, mt, mn), ("old", "tuned", "new")):
            show(ax, m, f"{t}: {name} at {v:g} m/s", lo=float(m.median()) - 3, hi=float(m.median()) + 35, ylim=(11, 20))
    fig.tight_layout()
