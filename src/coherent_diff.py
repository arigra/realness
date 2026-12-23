"""Differentiable, batched copy of the coherent CARRADA renderer (src/coherent_sim.py).

Same physics, same numbers, written for gradients and for B scenes at once. src/coherent_sim.py is not
changed (existing sets depend on its md5); this file imports its constants and the vehicle template geometry.

Objects are a flat list over the batch: `Objects.batch[n]` is the scene of object n, `Objects.cls[n]` is
0 pedestrian / 1 cyclist / 2 car (coherent class_id - 1). The continuous parameters (x0, y0, heading,
speed, rcs, gait_phase, rim_phase) are tensors and may require grad. The random draws that coherent_sim
makes per object (per-scatterer phase0 and scintillation) are passed in and stay frozen per sample.
Every object carries K = 60 scatterer slots (car 60, cyclist 30, pedestrian 9; unused slots have zero
amplitude).

What differs from coherent_sim, on purpose:
- hard keeps (range window, |az| < 90 deg, vehicle weights > 1e-10 ref) multiply the amplitude instead of
  dropping the scatterer, and the vehicle overshoot clamp is min(1, ref/current); both give the same map;
- the static scene does not move, so its complex grid is rendered once per scene (no grad) and reused;
- noise is passed in per frame (frozen per sample); `adc_noise` draws it as coherent_sim does;
- labels have a soft mode (sigmoid SNR gate, soft min/max box, Gaussian heatmap at the continuous centre).
  The hard mode reproduces coherent_sim's labels and rd_synth's boxes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Optional, Sequence

import torch

from src import coherent_sim as cs

SPEC = cs.CARRADA_SPEC
C_CH = SPEC.n_tx * SPEC.n_rx                          # 8 virtual channels
R, D = SPEC.n_range, SPEC.n_doppler
RES_R, RES_V = SPEC.range_res_m, SPEC.velocity_res_mps
LAMBDA = SPEC.wavelength_m
RR, DR = 8, 16                                        # RenderConfig() support radii
THERMAL = 1.0                                         # RenderConfig().thermal_noise_power_per_channel
ADC = THERMAL * 10.0 ** (-20.0 / 10.0)                # adc_noise_below_thermal_db = 20
NOISE_POWER = THERMAL + ADC                           # receiver and range gains are 1 for CARRADA
EPS, TAU = cs.EPS, cs.TAU
K = 60
SIZES = ((0.5, 0.5, 1.8), (1.7, 0.6, 1.8), (4.5, 1.8, 1.5))
N_SCAT = (9, 30, 60)
POS = torch.arange(C_CH, dtype=torch.float32) * 0.5  # contiguous virtual ULA, lambda units


# ----------------------------------------------------------------------------------------- kernels

def _dft_sum(delta: torch.Tensor, n: int) -> torch.Tensor:
    """cs._geometric_dft_sum with a gradient-safe denominator (same values)."""
    d = delta.to(torch.float64)
    denom = torch.sin(math.pi * d / n)
    small = denom.abs() < 1e-12
    ratio = torch.where(small, torch.full_like(d, float(n)), torch.sin(math.pi * d) / torch.where(small, 1.0, denom))
    phase = torch.exp(-1j * math.pi * d * (n - 1) / n)
    return (ratio.to(torch.complex128) * phase).to(torch.complex64)


def _hamming_response(delta: torch.Tensor, n: int) -> torch.Tensor:
    """cs.window_dft_response(delta, n, "hamming")."""
    d = delta.to(torch.float32)
    a0, a1, shift = 0.54, 0.46, n / (n - 1)
    h = a0 * _dft_sum(d, n) - 0.5 * a1 * _dft_sum(d - shift, n) - 0.5 * a1 * _dft_sum(d + shift, n)
    return h / float(a0 * n - a1)


def _doppler_bin(v_app: torch.Tensor) -> torch.Tensor:
    out = torch.remainder(SPEC.zero_doppler_bin + SPEC.approaching_bin_sign * v_app / RES_V, D)
    return torch.where(out >= float(D), out - float(D), out)


def _transform(x, y, z, vx, vy, vz):
    """cs.CoherentRDRenderer._transform for a static ego at the origin."""
    zr = z - SPEC.radar_height_m
    rng = torch.sqrt(x.square() + y.square() + zr.square()).clamp_min(1e-4)
    az = torch.atan2(x, y)
    horizontal = torch.sqrt(x.square() + y.square()).clamp_min(1e-4)
    el = torch.atan2(zr, horizontal)
    v_app = -(x * vx + y * vy + zr * vz) / rng
    return rng, az, el, v_app, horizontal


def _pre_snr_db(rcs, rng, az, el):
    beam = (-3.0 * (az / math.radians(SPEC.azimuth_half_power_deg)).pow(2)
            - 3.0 * (el / math.radians(SPEC.elevation_half_power_deg)).pow(2))
    return SPEC.ref_snr_db + (rcs - SPEC.ref_rcs_dbsm) - 40.0 * torch.log10(rng / SPEC.ref_range_m) + beam


def returns(x, y, z, vx, vy, vz, rcs, phase0, mask):
    """cs._effective_returns: fractional bins, azimuth, amplitude, phase. mask scales the amplitude."""
    rng, az, el, v_app, _ = _transform(x, y, z, vx, vy, vz)
    keep = (rng >= RES_R * 0.5) & (rng < SPEC.max_range_m) & (az.abs() < math.pi / 2)
    snr = _pre_snr_db(rcs, rng, az, el)
    amp = torch.exp(snr * (math.log(10.0) / 20.0)) * (keep & mask)
    phase = phase0 - 4.0 * math.pi * rng / LAMBDA
    return rng / RES_R, _doppler_bin(v_app), az, amp, phase


def splat(n_maps: int, idx: torch.Tensor, rb, db, az, amp, phase, chunk: int = 4096) -> torch.Tensor:
    """Coherent sum of point returns into complex grids (n_maps, C, R, D). idx[m] is the map of return m.
    Same kernel as cs.CoherentRDRenderer._add_batch (support floor +- 8 range, +- 16 Doppler, circular)."""
    dev = rb.device
    roff = torch.arange(-RR, RR + 1, device=dev)
    doff = torch.arange(-DR, DR + 1, device=dev)
    ch_pos = POS.to(dev)
    grid = torch.zeros(n_maps * C_CH * R * D, dtype=torch.complex64, device=dev)
    for a in range(0, rb.numel(), chunk):
        s = slice(a, a + chunk)
        rb_, db_, az_, m = rb[s], db[s], az[s], idx[s]
        ridx = torch.floor(rb_).long()[:, None] + roff[None, :]
        didx = torch.remainder(torch.floor(db_).long()[:, None] + doff[None, :], D)
        rkeep = (ridx >= 0) & (ridx < R)
        kr = _hamming_response(ridx.float() - rb_[:, None], R) * rkeep
        kd = _hamming_response(didx.float() - db_[:, None], D)
        base = amp[s].to(torch.complex64) * torch.exp(1j * phase[s].to(torch.complex64))
        spatial = torch.exp(1j * (TAU * ch_pos[None, :] * torch.sin(az_)[:, None]).to(torch.complex64))
        cb = base[:, None] * spatial                                                   # (M, C)
        contrib = cb[:, :, None, None] * kr[:, None, :, None] * kd[:, None, None, :]   # (M, C, 17, 33)
        lin = ridx.clamp(0, R - 1)[:, :, None] * D + didx[:, None, :]                  # (M, 17, 33)
        lin = (m[:, None, None, None] * C_CH + torch.arange(C_CH, device=dev)[None, :, None, None]) * (R * D) \
            + lin[:, None]
        grid = grid.index_add(0, lin.reshape(-1), contrib.reshape(-1))
    return grid.view(n_maps, C_CH, R, D)


# ----------------------------------------------------------------------------------------- objects

@dataclass
class Objects:
    batch: torch.Tensor        # (N,) long, scene index
    cls: torch.Tensor          # (N,) long, 0 ped / 1 cyc / 2 car
    x0: torch.Tensor           # (N,) m, position at t = 0 (x right, y forward)
    y0: torch.Tensor
    heading: torch.Tensor      # (N,) rad, 0 = +y, positive toward +x
    speed: torch.Tensor        # (N,) m/s
    rcs: torch.Tensor          # (N,) dBsm, total_rcs_dbsm
    gait_phase: torch.Tensor   # (N,) rad (pedestrians)
    rim_phase: torch.Tensor    # (N,) rad (cyclists: rim_theta0 offset)
    phase0: torch.Tensor       # (N, K) frozen scatterer phases
    scint: torch.Tensor        # (N, K) frozen scintillation, dB

    @staticmethod
    def polar(batch, cls, r0, az0, heading, speed, rcs, gait_phase, rim_phase, phase0, scint) -> "Objects":
        return Objects(batch, cls, r0 * torch.sin(az0), r0 * torch.cos(az0), heading, speed, rcs, gait_phase,
                       rim_phase, phase0, scint)

    @property
    def n(self) -> int:
        return self.batch.numel()

    def to(self, device) -> "Objects":
        return Objects(*[getattr(self, f.name).to(device) for f in fields(self)])


def _rot(x, y, c, s):
    return x * c + y * s, -x * s + y * c


_CAR = {}


def _car_geometry(device):
    """Deterministic part of cs._make_vehicle_template for the CARRADA car (4.5 x 1.8 x 1.5 m)."""
    if device not in _CAR:
        obj = cs.RadarObject(0, "car", 3, "vehicle", 0.0, 10.0, 0.0, 1.0, 10.0, *SIZES[2])
        q = cs._make_vehicle_template(obj, cs._Random(0))
        _CAR[device] = {k: q[k].to(device) for k in ("x", "y", "z", "nx", "ny", "base", "surface")}
    return _CAR[device]


def car_reference_power(scint: torch.Tensor) -> torch.Tensor:
    """(N, 60) scint -> (N,) peak far-field aspect power over 720 looks, as in cs._make_vehicle_template."""
    q = _car_geometry(scint.device)
    raw = q["base"] * cs.db_to_power(scint).to(scint.device)
    look = torch.arange(720, dtype=torch.float32, device=scint.device) * (TAU / 720.0)
    inc = (q["nx"][:, None] * torch.sin(look) + q["ny"][:, None] * torch.cos(look)).clamp_min(0.0)
    asp = torch.where(q["surface"][:, None], raw[:, :, None] * inc.square(), raw[:, :, None]).sum(1)
    return asp.max(1).values.clamp_min(EPS)


def _norm_rcs(total, weights, scint):
    """cs._normalize_rcs over the last axis."""
    w = weights.clamp_min(1e-8) * cs.db_to_power(scint).to(scint.device)
    w = w / w.sum(-1, keepdim=True).clamp_min(EPS)
    return total[..., None] + 10.0 * torch.log10(w.clamp_min(EPS))


def _ped(o: Objects, t: torch.Tensor):
    dev = t.device
    lx = torch.tensor([0.0, 0.0, -0.28, 0.28, -0.13, 0.13, -0.11, 0.11, 0.0], device=dev)
    lz = torch.tensor([1.15, 1.72, 1.05, 1.05, 0.05, 0.05, 0.55, 0.55, 0.90], device=dev)
    sign = torch.tensor([0.0, 0.0, 1.0, -1.0, -1.0, 1.0, -0.55, 0.55, 0.0], device=dev)
    amp = torch.tensor([0.0, 0.0, 0.35, 0.35, 0.45, 0.45, 0.22, 0.22, 0.0], device=dev)
    wts = torch.tensor([0.36, 0.12, 0.06, 0.06, 0.10, 0.10, 0.06, 0.06, 0.08], device=dev)
    hz = 1.8
    ph = (TAU * hz * t[None, :] + o.gait_phase[:, None])[..., None]           # (N, T, 1)
    ly = sign * amp * torch.sin(ph)
    vly = sign * amp * (TAU * hz) * torch.cos(ph)
    c, s = torch.cos(o.heading)[:, None, None], torch.sin(o.heading)[:, None, None]
    ox, oy = _rot(lx, ly, c, s)
    vx0, vy0 = o.speed * torch.sin(o.heading), o.speed * torch.cos(o.heading)
    cx = (o.x0[:, None] + vx0[:, None] * t)[..., None]
    cy = (o.y0[:, None] + vy0[:, None] * t)[..., None]
    rcs = _norm_rcs(o.rcs, wts, o.scint[:, :9])[:, None, :].expand_as(ly)
    return dict(x=cx + ox, y=cy + oy, z=lz.expand_as(ly), vx=vx0[:, None, None] + vly * s,
                vy=vy0[:, None, None] + vly * c, vz=torch.zeros_like(ly), rcs=rcs,
                phase0=o.phase0[:, None, :9].expand_as(ly), mask=torch.ones_like(ly, dtype=torch.bool))


def _cyc(o: Objects, t: torch.Tensor):
    dev = t.device
    wb, wr = 1.1, 0.35
    fx = torch.tensor([0.0, 0.0, -0.22, 0.22, 0.0, 0.0], device=dev)
    fy = torch.tensor([-0.45, 0.0, 0.2, 0.2, 0.45, 0.0], device=dev) * wb
    fz = torch.tensor([0.45, 0.75, 1.0, 1.0, 0.45, 1.35], device=dev)
    wts = torch.cat([torch.tensor([0.10, 0.12, 0.08, 0.08, 0.10, 0.22], device=dev),
                     torch.full((24,), 0.30 / 24, device=dev)])
    N, T = o.n, t.numel()
    c, s = torch.cos(o.heading)[:, None, None], torch.sin(o.heading)[:, None, None]
    sp = o.speed[:, None, None]
    theta0 = torch.arange(12, dtype=torch.float32, device=dev) * (TAU / 12.0) + o.rim_phase[:, None]   # (N, 12)
    omega = o.speed.clamp_min(0.05) / wr
    th = theta0[:, None, :] + (omega[:, None] * t)[..., None]                                       # (N, T, 12)
    ry = torch.cat([wr * torch.sin(th) - 0.5 * wb, wr * torch.sin(th) + 0.5 * wb], -1)
    rz = (wr + wr * torch.cos(th)).repeat(1, 1, 2)
    rvf = (sp + sp * torch.cos(th)).repeat(1, 1, 2)
    rvz = (-sp * torch.sin(th)).repeat(1, 1, 2)
    fox, foy = _rot(fx, fy, c, s)                                                                   # (N, 1, 6)
    rox, roy = _rot(torch.zeros_like(ry), ry, c, s)
    vx0, vy0 = o.speed * torch.sin(o.heading), o.speed * torch.cos(o.heading)
    cx = (o.x0[:, None] + vx0[:, None] * t)[..., None]
    cy = (o.y0[:, None] + vy0[:, None] * t)[..., None]
    x = torch.cat([(cx + fox).expand(N, T, 6), cx + rox], -1)
    y = torch.cat([(cy + foy).expand(N, T, 6), cy + roy], -1)
    z = torch.cat([fz.expand(N, T, 6), rz], -1)
    vx = torch.cat([vx0[:, None, None].expand(N, T, 6), rvf * s], -1)
    vy = torch.cat([vy0[:, None, None].expand(N, T, 6), rvf * c], -1)
    vz = torch.cat([torch.zeros(N, T, 6, device=dev), rvz], -1)
    rcs = _norm_rcs(o.rcs, wts, o.scint[:, :30])[:, None, :].expand(N, T, 30)
    return dict(x=x, y=y, z=z, vx=vx, vy=vy, vz=vz, rcs=rcs, phase0=o.phase0[:, None, :30].expand(N, T, 30),
                mask=torch.ones(N, T, 30, dtype=torch.bool, device=dev))


def _car(o: Objects, t: torch.Tensor):
    q = _car_geometry(t.device)
    N, T = o.n, t.numel()
    c, s = torch.cos(o.heading)[:, None, None], torch.sin(o.heading)[:, None, None]
    ox, oy = _rot(q["x"], q["y"], c, s)                                                             # (N, 1, 60)
    nx, ny = _rot(q["nx"], q["ny"], c, s)
    vx0, vy0 = o.speed * torch.sin(o.heading), o.speed * torch.cos(o.heading)
    x = (o.x0[:, None] + vx0[:, None] * t)[..., None] + ox                                         # (N, T, 60)
    y = (o.y0[:, None] + vy0[:, None] * t)[..., None] + oy
    rr = torch.sqrt(x.square() + y.square()).clamp_min(1e-4)
    inc = (nx * (-x / rr) + ny * (-y / rr)).clamp_min(0.0)
    raw = (q["base"] * cs.db_to_power(o.scint).to(t.device))[:, None, :]
    w = torch.where(q["surface"], raw * inc.square(), raw)
    ref = car_reference_power(o.scint)[:, None, None]
    w = w * torch.clamp(ref / w.sum(-1, keepdim=True).clamp_min(EPS), max=1.0)       # overshoot clamp
    keep = w > ref * 1e-10
    rcs = o.rcs[:, None, None] + 10.0 * torch.log10((w / ref).clamp_min(EPS))
    return dict(x=x, y=y, z=q["z"].expand(N, T, 60), vx=vx0[:, None, None].expand(N, T, 60),
                vy=vy0[:, None, None].expand(N, T, 60), vz=torch.zeros(N, T, 60, device=t.device), rcs=rcs,
                phase0=o.phase0[:, None, :].expand(N, T, 60), mask=keep)


def scatterers(o: Objects, t: torch.Tensor) -> dict:
    """Object scatterers at frame times t (T,): dict of (N, T, K) tensors (x, y, z, vx, vy, vz, rcs, phase0, mask)."""
    N, T = o.n, t.numel()
    out = {k: torch.zeros(N, T, K, device=t.device) for k in ("x", "y", "z", "vx", "vy", "vz", "rcs", "phase0")}
    out["y"] = out["y"] + 10.0          # harmless placeholder position for unused slots (masked out)
    out["mask"] = torch.zeros(N, T, K, dtype=torch.bool, device=t.device)
    for c, fn in enumerate((_ped, _cyc, _car)):
        sel = torch.nonzero(o.cls == c, as_tuple=True)[0]
        if not len(sel):
            continue
        sub = Objects(*[getattr(o, f.name)[sel] for f in fields(o)])
        part = fn(sub, t)
        k = N_SCAT[c]
        for key, v in part.items():
            out[key] = out[key].index_put((sel,), torch.nn.functional.pad(v.to(out[key].dtype), (0, K - k)))
    return out


# ----------------------------------------------------------------------------------------- rendering

def static_grid(clouds: Sequence[dict], device) -> torch.Tensor:
    """Complex grids (B, C, R, D) of each scene's static clutter (no grad); clouds[b] has x, y, z, rcs, phase0."""
    with torch.no_grad():
        idx = torch.cat([torch.full((c["x"].numel(),), b, dtype=torch.long) for b, c in enumerate(clouds)]).to(device)
        cat = {k: torch.cat([c[k] for c in clouds]).float().to(device) for k in ("x", "y", "z", "rcs", "phase0")}
        zero = torch.zeros_like(cat["x"])
        rb, db, az, amp, ph = returns(cat["x"], cat["y"], cat["z"], zero, zero, zero, cat["rcs"], cat["phase0"],
                                      torch.ones_like(zero, dtype=torch.bool))
        return splat(len(clouds), idx, rb, db, az, amp, ph)


def render(o: Objects, n_scenes: int, t: torch.Tensor, static: Optional[torch.Tensor] = None,
           noise: Optional[torch.Tensor] = None, noise2: Optional[torch.Tensor] = None,
           out: str = "db") -> torch.Tensor:
    """(B, T, R, D) maps. static: (B, C, R, D) complex; noise, noise2: (B, T, C, R, D) complex, added as
    coherent_sim adds its thermal and ADC noise (range gain is 1). out: "db" (as coherent_sim) or "power"."""
    T = t.numel()
    sc = scatterers(o, t)
    rb, db, az, amp, ph = returns(*(sc[k] for k in ("x", "y", "z", "vx", "vy", "vz", "rcs", "phase0", "mask")))
    idx = (o.batch[:, None, None] * T + torch.arange(T, device=t.device)[None, :, None]).expand(o.n, T, K)
    g = splat(n_scenes * T, idx.reshape(-1), rb.reshape(-1), db.reshape(-1), az.reshape(-1), amp.reshape(-1),
              ph.reshape(-1)).view(n_scenes, T, C_CH, R, D)
    if static is not None:
        g = g + static[:, None]
    if noise is not None:
        g = g + noise
    if noise2 is not None:
        g = g + noise2
    power = g.abs().square().sum(2)
    return 10.0 * torch.log10(power.clamp_min(EPS)) if out == "db" else power


def adc_noise(shape, power: float = NOISE_POWER, generator: Optional[torch.Generator] = None,
              device="cpu") -> torch.Tensor:
    """Windowed ADC-white complex noise in RD, (..., C, R, D), expected power `power` per cell and channel
    (cs.CoherentRDRenderer._complex_noise_from_adc). Thermal + ADC noise of CARRADA = one draw of power 1.01."""
    wr = cs.window(R, "hamming", device=device)
    wd = cs.window(D, "hamming", device=device)
    norm = float(wr.sum() * wd.sum())
    var = power * norm * norm / float(wr.square().sum() * wd.square().sum())
    z = torch.randn((*shape, 2), generator=generator, device=device)
    adc = torch.view_as_complex(z) * math.sqrt(var / 2.0) * wr[:, None] * wd[None, :]
    return torch.fft.fft2(adc, dim=(-2, -1)) / norm


# ----------------------------------------------------------------------------------------- labels

def _leak_db(n):
    from src.rd_synth import _leak_db as leak
    return torch.tensor(leak(n, "hamming"), dtype=torch.float32)


def _reach(snr, n):
    ok = snr[..., None] + _leak_db(n).to(snr.device) >= 0
    ar = torch.arange(ok.shape[-1], device=snr.device)
    return torch.where(ok, ar, 0).amax(-1).float()


def labels(o: Objects, t: torch.Tensor, tau_db: Optional[float] = None, tau_cell: float = 0.5) -> dict:
    """Per object and frame, (N, T): exists, range_bin (power centroid), doppler_bin (centre velocity),
    box (N, T, 4) = r1, d1, r2, d2. tau_db=None: hard, as coherent_sim labels + rd_synth boxes (no grad through
    the box). tau_db > 0: soft SNR gate sigmoid(snr / tau_db), soft min/max box (temperature tau_cell)."""
    sc = scatterers(o, t)
    rng, az, el, v_app, horiz = _transform(*(sc[k] for k in ("x", "y", "z", "vx", "vy", "vz")))
    valid = (rng >= RES_R * 0.5) & (rng < SPEC.max_range_m) & (az.abs() < math.pi / 2) & sc["mask"]
    snr = _pre_snr_db(sc["rcs"], rng, az, el) - 10.0 * math.log10(NOISE_POWER)      # output_snr_db, gains 1
    vx0, vy0 = o.speed * torch.sin(o.heading), o.speed * torch.cos(o.heading)
    cx, cy = o.x0[:, None] + vx0[:, None] * t, o.y0[:, None] + vy0[:, None] * t
    ch = torch.sqrt(cx.square() + cy.square())
    v_c = -(cx * vx0[:, None] + cy * vy0[:, None]) / ch.clamp_min(1e-6)
    d_lab = _doppler_bin(v_c)
    r_bins, d_bins = horiz / RES_R, SPEC.zero_doppler_bin + v_app / RES_V
    kr, kd = _reach(snr.detach(), R), _reach(snr.detach(), D)
    if tau_db is None:
        det = valid & (snr >= 0)
        w = torch.where(det, 10.0 ** (snr / 10.0), 0.0)
        rr = (w * horiz).sum(-1) / w.sum(-1).clamp_min(EPS)
        exists = det.any(-1) & (rr >= 0) & (rr < SPEC.max_range_m)
        with torch.no_grad():                         # rd_synth.spread_box (valid scatterers, snr >= 0 else max)
            sv = torch.where(valid, snr, -torch.inf)
            keep = sv >= 0
            keep = torch.where(keep.any(-1, keepdim=True), keep, valid & (sv == sv.amax(-1, keepdim=True)))
            rc, dc = torch.floor(r_bins + 0.5), torch.floor(d_bins + 0.5)
            big = torch.tensor(1e9, device=t.device)
            box = torch.stack([torch.where(keep, rc - kr, big).amin(-1).clamp(0, R - 1),
                               torch.where(keep, dc - kd, big).amin(-1).clamp(0, D - 1),
                               torch.where(keep, rc + kr, -big).amax(-1).clamp(0, R - 1),
                               torch.where(keep, dc + kd, -big).amax(-1).clamp(0, D - 1)], -1)
        return dict(exists=exists, range_bin=rr / RES_R, doppler_bin=d_lab, box=box)
    gate = torch.sigmoid(snr / tau_db) * valid
    w = 10.0 ** (snr / 10.0) * gate
    rr = (w * horiz).sum(-1) / w.sum(-1).clamp_min(EPS)
    exists = (1.0 - torch.prod(1.0 - gate, -1)) * torch.sigmoid((SPEC.max_range_m - rr) / tau_cell)
    lg = torch.log(gate.clamp_min(1e-30))

    def smax(v):
        return tau_cell * torch.logsumexp(v / tau_cell + lg, -1)

    box = torch.stack([(-smax(-(r_bins - kr))).clamp(0, R - 1), (-smax(-(d_bins - kd))).clamp(0, D - 1),
                       smax(r_bins + kr).clamp(0, R - 1), smax(d_bins + kd).clamp(0, D - 1)], -1)
    return dict(exists=exists, range_bin=rr / RES_R, doppler_bin=d_lab, box=box)


def soft_heatmap(o: Objects, lab: dict, n_scenes: int, n_classes: int = 3, min_overlap: float = 0.7) -> torch.Tensor:
    """(B, T, n_classes, R, D) CenterNet heatmap with the Gaussian at the continuous box centre, scaled by the
    soft existence. Sigma from the (detached) box extent as src/rd_detector.targets."""
    from src.rd_detector import gaussian_radius
    box, ex = lab["box"], lab["exists"].float()
    N, T = ex.shape
    dev = box.device
    cr, cd = (box[..., 0] + box[..., 2]) / 2, (box[..., 1] + box[..., 3]) / 2
    ext = (box[..., 2:] - box[..., :2] + 1).detach()
    sig = (2 * gaussian_radius(ext[..., 0], ext[..., 1], min_overlap).clamp_min(0).floor() + 1) / 6
    rr = torch.arange(R, device=dev).view(1, 1, R, 1)
    dd = torch.arange(D, device=dev).view(1, 1, 1, D)
    g = ex[..., None, None] * torch.exp(-((rr - cr[..., None, None]) ** 2 + (dd - cd[..., None, None]) ** 2)
                                        / (2 * sig[..., None, None] ** 2))                  # (N, T, R, D)
    slot = ((o.batch[:, None] * T + torch.arange(T, device=dev)) * n_classes + o.cls[:, None])  # (N, T)
    heat = torch.zeros(n_scenes * T * n_classes, R * D, device=dev)
    heat = heat.scatter_reduce(0, slot.reshape(-1, 1).expand(-1, R * D), g.reshape(N * T, R * D), "amax")
    return heat.view(n_scenes, T, n_classes, R, D)


# ----------------------------------------------------------------------------------------- coherent_sim bridge

def from_coherent(objects: Sequence, batch: int, device="cpu") -> Objects:
    """cs.RadarObject list (one scene) -> Objects with the same parameters and frozen draws."""
    rows = []
    for o in objects:
        q = o.template
        ph, sc = torch.zeros(K), torch.zeros(K)
        ph[:q["phase0"].numel()] = q["phase0"]
        sc[:q["scint_db"].numel()] = q["scint_db"]
        rim = float(q["rim_theta0"][0]) if "rim_theta0" in q else 0.0
        rows.append((o.class_id - 1, o.x0, o.y0, o.heading_rad, o.speed_mps, o.total_rcs_dbsm, o.gait_phase, rim, ph, sc))
    f = lambda i: torch.tensor([r[i] for r in rows], dtype=torch.float32)
    return Objects(torch.full((len(rows),), batch, dtype=torch.long), torch.tensor([r[0] for r in rows], dtype=torch.long),
                   f(1), f(2), f(3), f(4), f(5), f(6), f(7),
                   torch.stack([r[8] for r in rows]) if rows else torch.zeros(0, K),
                   torch.stack([r[9] for r in rows]) if rows else torch.zeros(0, K)).to(device)


def cat_objects(objs: Sequence[Objects]) -> Objects:
    return Objects(*[torch.cat([getattr(o, f.name) for o in objs]) for f in fields(Objects)])
