"""Step 4, one-way swaps on CARRADA (pre-registration: docs/notes/rd_swap_prereg.md).

The coherent simulator of step 2 (src/rd_synth.py's CoherentBoxes, default spec and scenario) with exactly ONE
component replaced by the old tuned simulator's version (src/tuned.py / src/carrada_sim.py):

  scenes      real-label scenes (results/tuning/carrada.json, 400 frames) instead of the statistical sampler
  strength    per-object SNR draw N(16, 2) dB + offsets (target 0.0, static 4.5 dB) instead of the link budget
  background  the old static scene (2,500 ground scatterers N(-25, 6) dBsm + poles) with the fitted clutter profile,
              at the old SNR, plus the fitted range gain added to the map, instead of the ground/pole model
  snr         the old SNR model (link budget, -24 (dep/40 deg)^2 elevation, cos^2 azimuth) instead of the coherent
              one (reference SNR, Gaussian two-way beam)
  windows     Hann in range, none in Doppler, instead of Hamming / Hamming
  labels      old existence rule (object in view; no SNR cutoff: label_min_snr_db is None in the tuned table) and old
              position (centre of the box of returns with SNR >= 0 dB); box extent still from the common noise-floor
              rule (src/rd_synth.spread_box), re-centred on that position

RNG isolation: gen_sequence draws the static scene and the objects with the shared generator exactly as coherent
does, so every later draw (render noise, phases) is the same as in the step-2 coherent set. A swapped component is
drawn afterwards from a second generator (seed SWAP_SEED + the sequence seed) and replaces the coherent draw.
With swap=None the class reproduces the step-2 coherent set (checked by scripts/rd_swap_check.py).

Sets are written in the step-2 format, size and seeds (src/rd_synth.py), under SIMS/current/carrada/coherent_swaps/.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.rd_synth import (D, N_TRAIN_SEQ, N_VAL_SEQ, R, SEED0, SEQ_LEN, SIMS, RDCache as _RDCache, _coherent_cls,
                          _objects, real_input_stats, spread_box)
from src.rd_tasks import N_FRAMES

SWAPS = ("scenes", "strength", "background", "snr", "windows", "labels")
OUT = {f"swap_{s}": SIMS / f"current/carrada/coherent_swaps/{s}/rd_task" for s in SWAPS}
SWAP_SEED = 1_000_000_000
TABLE = Path("results/tuning/carrada.json")
CODE = ("src/rd_swaps.py", "src/rd_synth.py", "src/coherent_sim.py", "src/carrada_sim.py", "src/tuned.py",
        str(TABLE))
OLD_LABEL_MAX_AZ_DEG = 80.0                # src/carrada_sim.py gen_sequence: in view = |az| < 80 deg


def _scatterer_snr(sim, cloud, ego):
    """Range bin, Doppler bin and output SNR (dB) of the cloud's valid scatterers, exactly as
    rd_synth.CoherentBoxes._box computes them."""
    spec = sim.spec
    rng, az, el, v_app, xr, yr = sim.renderer._transform(cloud, ego)
    horizontal = torch.sqrt(xr.square() + yr.square())
    valid = (rng >= spec.range_res_m * 0.5) & (rng < spec.max_range_m) & (az.abs() < math.pi / 2.0)
    rng, az, el, v_app, horizontal = rng[valid], az[valid], el[valid], v_app[valid], horizontal[valid]
    rcs, static = cloud.rcs_dbsm[valid], cloud.is_static[valid]
    pre = (spec.ref_snr_db + (rcs - spec.ref_rcs_dbsm) - 40.0 * torch.log10(rng / spec.ref_range_m)
           + sim.renderer._beam_gain_db(az, el)
           + torch.where(static, torch.tensor(sim.calibration.static_offset_db),
                         torch.tensor(sim.calibration.target_offset_db)))
    snr = sim.renderer.output_snr_db(pre, rng / spec.range_res_m)
    r_bins = horizontal / spec.range_res_m
    d_bins = spec.zero_doppler_bin + spec.approaching_bin_sign * v_app / spec.velocity_res_mps
    return r_bins, d_bins, snr


def _coherent_pre0(sim, cloud):
    """Coherent pre-receiver SNR of every scatterer for rcs = 0 dBsm, without calibration offsets."""
    spec = sim.spec
    rng, az, el, _, _, _ = sim.renderer._transform(cloud, sim._ego())
    return (spec.ref_snr_db - spec.ref_rcs_dbsm - 40.0 * torch.log10(rng / spec.ref_range_m)
            + sim.renderer._beam_gain_db(az, el))


def _old_snr(x, y, rcs):
    """The old simulators' SNR per scatterer in its peak cell (src/tuned.py _snr_db, src/carrada_sim.py _render):
    link budget at the 2-D range, -24 (dep / 40 deg)^2, two-way cos^2 azimuth pattern."""
    from src.carrada_sim import CarradaSpec, TrackScenario, _power_db
    spec, sc = CarradaSpec(), TrackScenario()
    rng, az = torch.sqrt(x ** 2 + y ** 2), torch.atan2(x, y)
    dep = torch.rad2deg(torch.atan2(torch.tensor(sc.radar_height_m), rng))
    return (_power_db(rcs, rng, spec) - 24.0 * (dep / sc.elevation_beam_deg) ** 2
            + 10 * sc.azimuth_pattern_power * torch.log10(torch.cos(az).abs().clamp(min=1e-3)))


def swap_simulator(swap, seed, device=None):
    """The coherent simulator for one sequence seed with component `swap` replaced (None: step-2 coherent)."""
    from src import coherent_sim as cs
    assert swap is None or swap in SWAPS, swap
    base = _coherent_cls()
    tb = json.loads(TABLE.read_text())
    dev = torch.device("cuda") if device is None else device

    class SwapCoherent(base):
        def _ego(self):
            return cs.EgoState()

        # ---------------------------------------------------------- 1. scenes
        def _label_scene_objects(self):
            """tuned._TunedTrack._objects/_from_label on coherent's object models: a real training frame's
            labelled objects (at most 8) at their range and Doppler; azimuth, speed (at least the radial one),
            side, RCS, body drawn as coherent draws them. Objects with no safe trajectory in 128 draws are dropped
            (coherent's own safety rule)."""
            shared, self.rnd = self.rnd, self.rnd2         # coherent's object code draws from self.rnd
            try:
                scene = tb["scenes"][int(self.rnd.randint(len(tb["scenes"])))]
                out = []
                for oid, lab in enumerate(scene[:8]):
                    o = self._from_label(lab, oid)
                    if o is None:
                        self.dropped_unsafe += 1
                    else:
                        out.append(o)
                return out
            finally:
                self.rnd = shared

        CLASSES = {1: ("pedestrian", "pedestrian", "pedestrian_speed_mps", (-4.0, 4.0), (0.5, 0.5, 1.8)),
                   2: ("cyclist", "bicycle", "cyclist_speed_mps", (2.0, 4.0), (1.7, 0.6, 1.8)),
                   3: ("car", "vehicle", "car_speed_mps", (10.0, 4.0), (4.5, 1.8, 1.5))}

        def _from_label(self, lab, oid):
            spec, rnd = self.spec, self.rnd
            name, model, speeds, rcs_draw, size = self.CLASSES[int(lab["cls"])]
            r0 = lab["range_bin"] * spec.range_res_m
            v_r = (lab["doppler_bin"] - spec.zero_doppler_bin) * spec.velocity_res_mps
            for _ in range(self.max_object_sampling_attempts):
                speed = max(float(rnd.u(*getattr(self.sc, speeds))), abs(v_r) * float(rnd.u(1.0, 1.3)), 0.05)
                az0 = math.radians(float(rnd.u(-60.0, 60.0)))
                x0, y0 = r0 * math.sin(az0), r0 * math.cos(az0)
                phi = math.acos(max(-1.0, min(1.0, v_r / speed)))
                heading = math.atan2(x0, y0) + math.pi + (phi if float(rnd.u(0, 1)) < 0.5 else -phi)
                obj = cs.RadarObject(object_id=oid, class_name=name, class_id=int(lab["cls"]), model=model,
                                     x0=x0, y0=y0, heading_rad=heading, speed_mps=speed,
                                     total_rcs_dbsm=float(rnd.n(*rcs_draw)), length_m=size[0], width_m=size[1],
                                     height_m=size[2], gait_phase=float(rnd.u(0.0, cs.TAU)))
                if self._trajectory_is_safe(obj):
                    break
            else:
                return None
            if model == "vehicle":                          # as BaseSimulator._make_object
                obj.template = cs._make_vehicle_template(obj, rnd)
            elif model == "pedestrian":
                obj.template = {"phase0": rnd.u(0.0, cs.TAU, (9,)), "scint_db": rnd.n(0.0, 2.5, (9,))}
            else:
                n = 6 + 24
                obj.template = {"phase0": rnd.u(0.0, cs.TAU, (n,)), "scint_db": rnd.n(0.0, 2.5, (n,)),
                                "rim_theta0": torch.arange(12, dtype=torch.float32) * (cs.TAU / 12.0)
                                + float(rnd.u(0.0, cs.TAU))}
            return obj

        # -------------------------------------------------------- 2. strength
        def _set_strength(self, obj, cloud):
            """tuned._returns with target_snr_db: shift the object's RCS so its strongest (valid) scatterer has
            the object's drawn SNR (coherent's pre-receiver SNR, before the target offset)."""
            if cloud.n == 0:
                return cloud
            rng, az, el, _, _, _ = self.renderer._transform(cloud, self._ego())
            valid = (rng >= self.spec.range_res_m * 0.5) & (rng < self.spec.max_range_m) & (az.abs() < math.pi / 2)
            if not bool(valid.any()):
                return cloud
            pre = cloud.rcs_dbsm + _coherent_pre0(self, cloud)
            cloud.rcs_dbsm = cloud.rcs_dbsm + (self.snr_draw[obj.object_id] - float(pre[valid].max()))
            return cloud

        # ------------------------------------------------------ 3. background
        def _old_static(self):
            """src/carrada_sim.py _static (draw order kept) + tuned's clutter profile, rendered at the old SNR.
            Positions are mapped bin for bin (x, y scaled by the range-cell ratio 0.1953125 / 0.2), so the old
            background, the per-row clutter profile and the per-row range gain stay on the rows they were fitted
            to; z = 0 (the old ground plane)."""
            from src.carrada_sim import CarradaSpec, TrackScenario
            from src.tuned import _at_range
            old, sc, g = CarradaSpec(), TrackScenario(), self.g2
            u = lambda lo, hi, size: torch.rand(size, generator=g) * (hi - lo) + lo
            nrm = lambda mean, std, size: torch.randn(size, generator=g) * std + mean
            m = sc.ground_scatterers
            gx, gy = u(-30.0, 30.0, (m,)), u(0.5, old.max_range_m, (m,))
            grcs = nrm(*sc.ground_rcs_dbsm, (m,))
            n_poles = int(torch.poisson(torch.tensor(sc.poles_mean), generator=g))
            gx = torch.cat([gx, u(-20.0, 20.0, (n_poles,))])
            gy = torch.cat([gy, u(2.0, old.max_range_m - 2, (n_poles,))])
            grcs = torch.cat([grcs, nrm(*sc.pole_rcs_dbsm, (n_poles,))])
            grcs = grcs + _at_range(tb["clutter_profile_db"], torch.sqrt(gx ** 2 + gy ** 2), old.range_res_m)
            snr = _old_snr(gx, gy, grcs)
            k = self.spec.range_res_m / old.range_res_m
            n = gx.numel()
            cloud = cs.ScattererCloud(
                x=gx * k, y=gy * k, z=torch.zeros(n), vx=torch.zeros(n), vy=torch.zeros(n), vz=torch.zeros(n),
                rcs_dbsm=torch.zeros(n), phase0=u(0.0, cs.TAU, (n,)),
                object_id=torch.full((n,), -1, dtype=torch.long), class_id=torch.zeros(n, dtype=torch.long),
                is_static=torch.ones(n, dtype=torch.bool))
            cloud.rcs_dbsm = snr - _coherent_pre0(self, cloud)
            return cloud

        # ------------------------------------------------------------ 4. snr
        def _old_snr_model(self, cloud):
            """Re-express every scatterer's RCS so that coherent's SNR formula yields the old SNR model's value."""
            if cloud.n == 0:
                return cloud
            old = _old_snr(cloud.x, cloud.y, cloud.rcs_dbsm)
            cloud.rcs_dbsm = old - _coherent_pre0(self, cloud)
            return cloud

        # --------------------------------------------------------- 6. labels
        def _labels_for_frame(self, objects, clouds, ego, mode, snr_threshold_db=0.0, moving_only=False,
                              time_s=0.0):
            if self.swap != "labels":
                return super()._labels_for_frame(objects, clouds, ego, mode, snr_threshold_db, moving_only, time_s)
            out = []
            spec = self.spec
            for obj, cloud in zip(objects, clouds):
                if cloud.n == 0:
                    continue
                r2 = torch.sqrt(cloud.x ** 2 + cloud.y ** 2)       # old in-view rule, on all returns
                az = torch.atan2(cloud.x, cloud.y)
                if not (0.5 < float(r2.min()) and float(r2.max()) < spec.max_range_m
                        and float(az.abs().max()) < math.radians(OLD_LABEL_MAX_AZ_DEG)):
                    continue
                r_bins, d_bins, snr = _scatterer_snr(self, cloud, ego)
                if snr.numel() == 0:
                    continue
                snr = snr - snr_threshold_db
                keep = snr >= 0                                   # old position: box of the returns >= 0 dB
                if not bool(keep.any()):
                    keep = snr == snr.max()
                cr = float(r_bins[keep].min() + r_bins[keep].max()) / 2
                cd = float(d_bins[keep].min() + d_bins[keep].max()) / 2
                b = spread_box(r_bins.cpu().numpy(), d_bins.cpu().numpy(), snr.cpu().numpy(),
                               (spec.range_window, spec.doppler_window))
                hr, hd = b[2] - b[0] + 1, b[3] - b[1] + 1
                r1, d1 = math.floor(cr - (hr - 1) / 2 + 0.5), math.floor(cd - (hd - 1) / 2 + 0.5)
                box = [int(np.clip(r1, 0, R - 1)), int(np.clip(d1, 0, D - 1)),
                       int(np.clip(r1 + hr - 1, 0, R - 1)), int(np.clip(d1 + hd - 1, 0, D - 1))]
                out.append({"id": obj.object_id, "cls": obj.class_id, "name": obj.class_name, "box": box,
                            "extent_box": b, "old_centre": (cr, cd)})
            return out

        # ------------------------------------------------------------ sequence
        def gen_sequence(self):
            """CarradaSimulator.gen_sequence with the swap hooks; the shared-RNG draws are coherent's."""
            self._trajectory_rejections = 0
            self.dropped_unsafe = 0
            static = self._static()
            objects = self._objects()
            if self.swap == "scenes":
                objects = self._label_scene_objects()
            if self.swap == "strength":
                self.snr_draw = {o.object_id: float(self.rnd2.n(*tb["target_snr_db"])) for o in objects}
            if self.swap == "background":
                static = self._old_static()
            if self.swap == "snr":
                static = self._old_snr_model(static)
            frames, labels = [], []
            for i in range(self.L):
                t = i * self.spec.frame_interval_s
                obj_clouds = [cs.object_cloud(o, t, (0.0, 0.0)) for o in objects]
                if self.swap == "strength":
                    obj_clouds = [self._set_strength(o, c) for o, c in zip(objects, obj_clouds)]
                if self.swap == "snr":
                    obj_clouds = [self._old_snr_model(c) for c in obj_clouds]
                cloud = cs.ScattererCloud.cat([static, *obj_clouds])
                ego = self._ego()
                x = self.renderer.render(cloud, ego)
                if self.swap == "background":
                    x = x + torch.as_tensor(tb["range_gain_db"], dtype=x.dtype)[:, None]
                frames.append(x)
                labels.append(self._labels_for_frame(objects, obj_clouds, ego, self.sc.label_mode,
                                                     self.sc.label_snr_threshold_db, time_s=t))
            return {"x": torch.stack(frames), "labels": labels, "classes": [o.class_id for o in objects],
                    "meta": {"sensor": self.spec.name, "physics": "coherent", "swap": self.swap,
                             "trajectory_sampling_rejections": self._trajectory_rejections,
                             "dropped_unsafe_label_objects": self.dropped_unsafe}}

    spec = cs.CarradaSpec(range_window="hann", doppler_window="none") if swap == "windows" else cs.CARRADA_SPEC
    cal = (cs.CalibrationProfile(target_offset_db=float(tb["contrast"]["target_db"]),
                                 static_offset_db=float(tb["contrast"]["static_db"]))
           if swap == "strength" else cs.CalibrationProfile())
    sim = SwapCoherent(spec=spec, seq_len=SEQ_LEN, generator=torch.Generator().manual_seed(seed), device=dev,
                       calibration=cal)
    sim.swap = swap
    sim.g2 = torch.Generator().manual_seed(SWAP_SEED + seed)
    sim.rnd2 = cs._Random(generator=sim.g2)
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


def _swap_split(source, split):
    """rd_synth._sim_split with the swap simulator."""
    swap = source.removeprefix("swap_")
    n_seq = N_TRAIN_SEQ if split == "train" else N_VAL_SEQ
    rd = np.zeros((n_seq * SEQ_LEN, R, D), np.float32)
    keys, sample_idx, objs, dropped = [], [], [], 0
    for i in range(n_seq):
        o = swap_simulator(swap, SEED0[split] + i).gen_sequence()
        dropped += o["meta"]["dropped_unsafe_label_objects"]
        x = o["x"].float().cpu().numpy()
        assert x.shape == (SEQ_LEN, R, D), x.shape
        rd[i * SEQ_LEN:(i + 1) * SEQ_LEN] = x
        for t in range(N_FRAMES - 1, SEQ_LEN):
            sample_idx.append(i * SEQ_LEN + t)
            keys.append(f"{source}/{i:05d}/{t:02d}")
            objs.append(_objects(o["labels"][t]))
        if i % 100 == 0:
            print(f"{source} {split}: {i}/{n_seq} sequences", flush=True)
    return rd, sample_idx, keys, objs, dropped


def build(source, force=False):
    """rd_synth.build for a swap source (same normalisation, file format and info.json fields)."""
    out = OUT[source]
    md5 = hashlib.md5(b"".join(Path(p).read_bytes() for p in CODE)).hexdigest()
    info_p = out / "info.json"
    if info_p.exists() and not force and json.loads(info_p.read_text()).get("code_md5") == md5:
        return out
    out.mkdir(parents=True, exist_ok=True)
    mu_r, sd_r = real_input_stats()
    parts = {s: _swap_split(source, s) for s in ("train", "val")}
    mu_s, sd_s = float(parts["train"][0].mean()), float(parts["train"][0].std())
    info = {"source": source, "seq_len": SEQ_LEN, "code_md5": md5, "source_train_mean": mu_s,
            "source_train_std": sd_s, "real_train_input_mean": mu_r, "real_train_input_std": sd_r}
    for split, (rd, sample_idx, keys, objs, dropped) in parts.items():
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
        info[f"{split}_dropped_unsafe_label_objects"] = dropped
        if len(flat):
            info[f"{split}_objects_by_class"] = np.bincount(flat[:, 0], minlength=3).tolist()
            info[f"{split}_median_box_size_by_class"] = {
                c: np.median(flat[flat[:, 0] == k][:, [3, 4]] - flat[flat[:, 0] == k][:, [1, 2]] + 1, 0).tolist()
                for k, c in enumerate(("pedestrian", "cyclist", "car")) if (flat[:, 0] == k).any()}
    info_p.write_text(json.dumps(info, indent=1))
    return out
