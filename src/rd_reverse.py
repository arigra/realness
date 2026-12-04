"""Step 4b, reverse swaps on CARRADA (pre-registration: docs/notes/rd_swap_prereg.md).

The old tuned simulator of step 2 (src/tuned.py, results/tuning/best.json's CARRADA switches: processing,
range_gain, scenes, label, body, clutter_profile; boxes by src/rd_synth.py's noise-floor rule) with exactly ONE
component taken from the coherent simulator (src/coherent_sim.py):

  scenes      coherent's statistical sampler (empty probability, 1-2 objects, class weights, range 3-45 m,
              +/-60 deg, class speeds, heading kinds, safe trajectories) instead of the real-label scenes; objects
              placed bin for bin (positions x 0.2 / 0.1953125)
  strength    coherent's object RCS, drawn once per object N(-4 / 2 / 10, 4) dBsm (pedestrian / cyclist / car),
              instead of the old RCS (car 10 dBsm; person and rider U(-10, 5) dBsm drawn every frame): every
              scatterer of the object shifted by (coherent draw - old nominal)
  background  coherent's ground (900 scatterers, sigma0 -25 dB) and pole model at coherent's SNR, placed bin for bin,
              instead of the old static scene + clutter profile + range gain (both removed)
  snr         coherent's SNR model (reference SNR - 40 log r, Gaussian two-way beam, receiver/ADC noise; ranges taken
              bin for bin, z = 0) for every scatterer, instead of the link budget + elevation + cos^2 azimuth
  windows     Hamming / Hamming instead of Hann / none
  labels      coherent's existence (any return with SNR >= 0 dB, label range inside the grid) and position (range:
              SNR-power-weighted mean of the detectable returns; Doppler: the object centre's radial velocity),
              box extent from the common noise-floor rule re-centred on that position, instead of the old in-view
              rule and the noise-floor box

RNG isolation: the old simulator draws from one generator in a data-dependent order (per-frame person RCS, per-frame
phases of every rendered scatterer, the noise generator's seed at the first frame). gen_sequence makes every draw the
baseline makes, in the same order and count, on the shared generator; a swapped part draws from a second generator
(seed SWAP_SEED + the sequence seed). With swap=None it reproduces the step-2 tuned set (scripts/rd_swap_check.py).
"""
import contextlib
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.rd_swaps import SWAP_SEED, SWAPS
from src.rd_synth import (D, N_TRAIN_SEQ, N_VAL_SEQ, R, SEED0, SEQ_LEN, SIMS, RDCache as _RDCache, _objects,
                          real_input_stats, spread_box)
from src.rd_tasks import N_FRAMES

OUT = {f"rev_{s}": SIMS / f"older/carrada/tuned_reverse_swaps/{s}/rd_task" for s in SWAPS}
CODE = ("src/rd_reverse.py", "src/rd_swaps.py", "src/rd_synth.py", "src/coherent_sim.py", "src/carrada_sim.py",
        "src/tuned.py", "src/radar.py", "results/tuning/carrada.json", "results/tuning/best.json")
COHERENT_RCS = {1: (-4.0, 4.0), 2: (2.0, 4.0), 3: (10.0, 4.0)}      # coherent_sim.CarradaSimulator._objects


class ReverseMixin:
    """Mixed in before tuned.TunedCarrada; set swap, g2, box_windows after construction."""

    trace = None

    def _u(self, lo, hi, size=()):
        v = super()._u(lo, hi, size)
        self._last_u = v
        return v

    @contextlib.contextmanager
    def _on(self, g):
        shared, self.g = self.g, g
        try:
            yield
        finally:
            self.g = shared

    def _coherent(self):
        from src import coherent_sim as cs
        return cs.CarradaSimulator(seq_len=self.L, generator=self.g2, device=torch.device("cpu"))

    @property
    def _k(self):
        """Coherent metres -> old metres, bin for bin."""
        from src import coherent_sim as cs
        return self.spec.range_res_m / cs.CARRADA_SPEC.range_res_m

    # ------------------------------------------------------------------ SNR models
    def _old_snr(self, px, py, rcs):            # tuned._TunedTrack._snr_db
        from src.carrada_sim import _power_db
        spec, sc = self.spec, self.sc
        rng, az = torch.sqrt(px ** 2 + py ** 2), torch.atan2(px, py)
        dep = torch.rad2deg(torch.atan2(torch.tensor(sc.radar_height_m), rng))
        return (_power_db(rcs, rng, spec) - 24.0 * (dep / sc.elevation_beam_deg) ** 2
                + 10 * sc.azimuth_pattern_power * torch.log10(torch.cos(az).abs().clamp(min=1e-3)))

    def _coh_snr(self, x, y, z, rcs, coh=None):
        """coherent output SNR of scatterers at coherent positions (m), static offset 0."""
        coh = coh or self._coh_ref
        spec, ren = coh.spec, coh.renderer
        zr = z - spec.radar_height_m
        rng = torch.sqrt(x ** 2 + y ** 2 + zr ** 2).clamp_min(1e-4)
        az = torch.atan2(x, y)
        el = torch.atan2(zr, torch.sqrt(x ** 2 + y ** 2).clamp_min(1e-4))
        pre = (spec.ref_snr_db + (rcs - spec.ref_rcs_dbsm) - 40.0 * torch.log10(rng / spec.ref_range_m)
               + ren._beam_gain_db(az, el))
        return ren.output_snr_db(pre, rng / spec.range_res_m)

    def _snr(self, px, py, rcs):
        """The SNR this version renders with (boxes and labels use it)."""
        if self.swap == "snr":
            k = self._k
            return self._coh_snr(px / k, py / k, torch.zeros_like(px), rcs)
        return self._old_snr(px, py, rcs)

    # ------------------------------------------------------------------ swapped parts
    def _coherent_scene(self):
        out = []
        for o in self._coherent()._objects():
            k = self._k
            x0, y0 = o.x0 * k, o.y0 * k
            d = {"cls": o.class_id, "id": o.object_id, "x0": x0, "y0": y0, "vx": o.vx, "vy": o.vy,
                 "speed": o.speed_mps, "phase": o.gait_phase}
            if o.class_id == 3:
                with self._on(self.g2):
                    d["car"] = self._car_outline(o.heading_rad)
            out.append(d)
        return out

    def _coherent_static(self):
        coh = self._coherent()
        c = coh._static()
        snr = self._coh_snr(c.x, c.y, c.z, c.rcs_dbsm)
        k = self._k
        x, y = c.x * k, c.y * k
        return x, y, snr - self._old_snr(x, y, torch.zeros_like(x))

    def _strength(self, o, ret, u):
        if ret is None:
            return None
        px, py, v_app, rcs = ret
        nominal = o.get("rcs_dbsm", self.sc.car_rcs_dbsm) if o["cls"] == 3 else float(u)
        return px, py, v_app, rcs + (self.rcs_draw[o["id"]] - nominal)

    # ------------------------------------------------------------------ labels
    def _label_box(self, o, t, px, py, v_app, rcs):
        spec = self.spec
        rng, az = torch.sqrt(px ** 2 + py ** 2), torch.atan2(px, py)
        d_all = spec.zero_doppler + v_app / spec.velocity_res_mps
        if self.swap != "labels":                     # old: in view; box = the noise-floor rule
            if not (0.5 < float(rng.min()) and float(rng.max()) < spec.max_range_m
                    and float(az.abs().max()) < math.radians(80)):
                return None
            box = spread_box((rng / spec.range_res_m).numpy(), d_all.numpy(), self._snr(px, py, rcs).numpy(),
                             self.box_windows)
            return {"id": o["id"], "cls": o["cls"], "box": box}
        valid = (rng >= spec.range_res_m * 0.5) & (rng < spec.max_range_m) & (az.abs() < math.pi / 2)
        if not bool(valid.any()):
            return None
        snr = self._snr(px[valid], py[valid], rcs[valid])
        det = snr >= 0
        if not bool(det.any()):                       # coherent: no detectable return, no label
            return None
        w = 10 ** (snr[det] / 10)
        rr = float((w * rng[valid][det]).sum() / w.sum())
        cx, cy = o["x0"] + o["vx"] * t, o["y0"] + o["vy"] * t
        vv = -(o["vx"] * cx + o["vy"] * cy) / max(math.hypot(cx, cy), 1e-6)
        if not 0.0 <= rr < spec.max_range_m:
            return None
        b = spread_box((rng[valid] / spec.range_res_m).numpy(), d_all[valid].numpy(), snr.numpy(), self.box_windows)
        cr, cd = rr / spec.range_res_m, spec.zero_doppler + vv / spec.velocity_res_mps
        hr, hd = b[2] - b[0] + 1, b[3] - b[1] + 1
        r1, d1 = math.floor(cr - (hr - 1) / 2 + 0.5), math.floor(cd - (hd - 1) / 2 + 0.5)
        box = [int(np.clip(r1, 0, R - 1)), int(np.clip(d1, 0, D - 1)),
               int(np.clip(r1 + hr - 1, 0, R - 1)), int(np.clip(d1 + hd - 1, 0, D - 1))]
        return {"id": o["id"], "cls": o["cls"], "box": box, "extent_box": b}

    # ------------------------------------------------------------------ rendering
    def _kept(self, x, y):
        spec = self.spec
        rng, az = torch.sqrt(x ** 2 + y ** 2), torch.atan2(x, y)
        return (rng > 0.1) & (rng < spec.max_range_m) & (az.abs() < math.pi / 2)

    def _render_ph(self, x, y, v_app, rcs, ph):
        """carrada_sim.CarradaSimulator._render with the phase draws given (ph: torch.rand of the kept count)."""
        spec, sc = self.spec, self.sc
        keep = self._kept(x, y)
        rng, az = torch.sqrt(x ** 2 + y ** 2)[keep], torch.atan2(x, y)[keep]
        v_app, rcs = v_app[keep], rcs[keep]
        dep = torch.rad2deg(torch.atan2(torch.tensor(sc.radar_height_m), rng))
        from src.carrada_sim import _power_db
        p = (_power_db(rcs, rng, spec) - 24.0 * (dep / sc.elevation_beam_deg) ** 2
             + 10 * sc.azimuth_pattern_power * torch.log10(torch.cos(az).abs().clamp(min=1e-3)))
        rb = (rng / spec.range_res_m).to(self.device)
        db = (v_app / spec.velocity_res_mps).to(self.device)
        amp = (10 ** (p / 20)).to(self.device)
        phase0 = (ph * 2 * math.pi).to(self.device)
        rt = torch.exp(2j * math.pi * torch.outer(self.n_idx, rb) / spec.n_range)
        dt = torch.exp(2j * math.pi * torch.outer(db, self.k_idx) / spec.n_doppler)
        win = torch.outer(self.win_r, self.win_d)
        norm = float(self.win_r.sum() * self.win_d.sum())
        sin_az = torch.sin(az).to(self.device)
        power = torch.zeros(spec.n_range, spec.n_doppler, device=self.device)
        for m in range(spec.n_virtual):
            a = amp * torch.exp(1j * (phase0 + math.pi * m * sin_az))
            rd = torch.fft.fft2((rt * a.unsqueeze(0)) @ dt * win, dim=(0, 1)) / norm
            power += rd.abs() ** 2
        return torch.roll(power, spec.zero_doppler, dims=1)

    def _to_render_rcs(self, x, y, rcs):
        """snr swap: the RCS for which the old formula in _render gives coherent's SNR."""
        if self.swap != "snr":
            return rcs
        return rcs + self._snr(x, y, rcs) - self._old_snr(x, y, rcs)

    # ------------------------------------------------------------------ sequence
    def gen_sequence(self):
        """carrada_sim.CarradaSimulator.gen_sequence + tuned (range gain) + boxes, with the swap hooks. Every draw
        of the baseline is made on the shared generator, in its order."""
        spec = self.spec
        from src import coherent_sim as cs
        self._coh_ref = cs.CarradaSimulator(seq_len=self.L, generator=torch.Generator().manual_seed(0),
                                            device=torch.device("cpu"))
        gx, gy, grcs = self._static()
        objects = self._objects()
        sx, sy, srcs = self._coherent_static() if self.swap == "background" else (gx, gy, grcs)
        sobjs = self._coherent_scene() if self.swap == "scenes" else objects
        if self.swap == "strength":
            self.rcs_draw = {o["id"]: float(torch.randn((), generator=self.g2) * COHERENT_RCS[o["cls"]][1]
                                            + COHERENT_RCS[o["cls"]][0]) for o in sobjs}
        frames, labels = [], []
        for l in range(self.L):
            t = l * spec.frame_interval_s
            base = []
            for o in objects:                         # baseline draws (person RCS per frame)
                self._last_u = None
                base.append((o, self._returns(o, t), self._last_u))
            if self.swap == "scenes":
                with self._on(self.g2):
                    rets = [(o, self._returns(o, t)) for o in sobjs]
            elif self.swap == "strength":
                rets = [(o, self._strength(o, r, u)) for o, r, u in base]
            else:
                rets = [(o, r) for o, r, _ in base]
            xs, ys, vs, rs, fl = [sx], [sy], [torch.zeros_like(sx)], [srcs], []
            for o, ret in rets:
                if ret is None:
                    continue
                px, py, v_app, rcs = ret
                xs.append(px); ys.append(py); vs.append(v_app); rs.append(rcs)
                lab = self._label_box(o, t, px, py, v_app, rcs)
                if lab is not None:
                    fl.append(lab)
            x, y, v, rcs = torch.cat(xs), torch.cat(ys), torch.cat(vs), torch.cat(rs)
            bx = torch.cat([gx] + [r[0] for _, r, _ in base if r is not None])
            by = torch.cat([gy] + [r[1] for _, r, _ in base if r is not None])
            ph = torch.rand(int(self._kept(bx, by).sum()), generator=self.g)      # baseline phase draws
            if self.swap in ("scenes", "background"):
                ph = torch.rand(int(self._kept(x, y).sum()), generator=self.g2)
            rcs_r = self._to_render_rcs(x, y, rcs)
            power = self._render_ph(x, y, v, rcs_r, ph)
            noise = self._noise()
            frames.append(10 * torch.log10(power + noise + 1e-12).cpu())
            labels.append(fl)
            if self.trace is not None:
                ns = len(sx)
                self.trace.append({"noise": noise.cpu(), "phases": ph,
                                   "static_geometry": torch.cat([sx, sy]), "static_level": rcs_r[:ns],
                                   "object_geometry": torch.cat([x[ns:], y[ns:], v[ns:]]), "object_level": rcs_r[ns:],
                                   "map_power": power.cpu()})
        out = torch.stack(frames)
        if self.range_gain_db is not None:
            out = out + self.range_gain_db[None, :, None]
        return {"x": out, "labels": labels, "classes": [o["cls"] for o in sobjs],
                "meta": {"swap": self.swap}}


def reverse_simulator(swap, seed, device=None):
    """The tuned simulator for one sequence seed with component `swap` from coherent (None: step-2 tuned)."""
    from src.tuned import simulator
    assert swap is None or swap in SWAPS, swap
    best = list(json.loads(Path("results/tuning/best.json").read_text())["carrada"])
    if swap == "windows":
        best.remove("processing")
    if swap == "background":
        best = [s for s in best if s not in ("range_gain", "clutter_profile")]
    g = torch.Generator().manual_seed(seed)
    sim = simulator("carrada", tuple(best), g, torch.device("cuda") if device is None else device,
                    mixin=ReverseMixin, seq_len=SEQ_LEN)
    sim.swap = swap
    sim.g2 = torch.Generator().manual_seed(SWAP_SEED + seed)
    sim.box_windows = ("hann", "none") if "processing" in best else ("hamming", "hamming")
    return sim


# ------------------------------------------------------------- builder (step 2's format, size and seeds)

class RDCache(_RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def _split(source, split):
    swap = source.removeprefix("rev_")
    n_seq = N_TRAIN_SEQ if split == "train" else N_VAL_SEQ
    rd = np.zeros((n_seq * SEQ_LEN, R, D), np.float32)
    keys, sample_idx, objs = [], [], []
    for i in range(n_seq):
        o = reverse_simulator(swap, SEED0[split] + i).gen_sequence()
        x = o["x"].float().cpu().numpy()
        assert x.shape == (SEQ_LEN, R, D), x.shape
        rd[i * SEQ_LEN:(i + 1) * SEQ_LEN] = x
        for t in range(N_FRAMES - 1, SEQ_LEN):
            sample_idx.append(i * SEQ_LEN + t)
            keys.append(f"{source}/{i:05d}/{t:02d}")
            objs.append(_objects(o["labels"][t]))
        if i % 100 == 0:
            print(f"{source} {split}: {i}/{n_seq} sequences", flush=True)
    return rd, sample_idx, keys, objs


def build(source, force=False):
    """rd_synth.build for a reverse-swap source (same normalisation, file format and info.json fields)."""
    out = OUT[source]
    md5 = hashlib.md5(b"".join(Path(p).read_bytes() for p in CODE)).hexdigest()
    info_p = out / "info.json"
    if info_p.exists() and not force and json.loads(info_p.read_text()).get("code_md5") == md5:
        return out
    out.mkdir(parents=True, exist_ok=True)
    mu_r, sd_r = real_input_stats()
    parts = {s: _split(source, s) for s in ("train", "val")}
    mu_s, sd_s = float(parts["train"][0].mean()), float(parts["train"][0].std())
    info = {"source": source, "seq_len": SEQ_LEN, "code_md5": md5, "source_train_mean": mu_s,
            "source_train_std": sd_s, "real_train_input_mean": mu_r, "real_train_input_std": sd_r}
    for split, (rd, sample_idx, keys, objs) in parts.items():
        rd = (rd - mu_s) / sd_s * sd_r + mu_r
        n_obj = np.array([len(o) for o in objs])
        flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, rd=rd.astype(np.float32), sample_idx=np.array(sample_idx), keys=np.array(keys),
                 n_obj=n_obj, objs=flat)
        tmp.rename(out / f"{split}.npz")
        info[f"{split}_samples"] = len(sample_idx)
        info[f"{split}_objects"] = int(n_obj.sum())
        info[f"{split}_frames_with_objects"] = float((n_obj > 0).mean())
        if len(flat):
            info[f"{split}_objects_by_class"] = np.bincount(flat[:, 0], minlength=3).tolist()
            info[f"{split}_median_box_size_by_class"] = {
                c: np.median(flat[flat[:, 0] == k][:, [3, 4]] - flat[flat[:, 0] == k][:, [1, 2]] + 1, 0).tolist()
                for k, c in enumerate(("pedestrian", "cyclist", "car")) if (flat[:, 0] == k).any()}
    info_p.write_text(json.dumps(info, indent=1))
    return out
