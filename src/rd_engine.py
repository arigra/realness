"""Step 4c, engine sub-swaps on CARRADA (pre-registration: docs/notes/rd_engine_prereg.md).

The coherent simulator of step 2 (src/rd_synth.py's CoherentBoxes, default spec, scenario and calibration) with
exactly ONE piece of the rendering engine replaced by the old engine's (src/carrada_sim.py, which the old tuned
simulator renders with):

  temporal  every scatterer (static and objects) gets a new random phase every frame, and the pedestrian / cyclist
            total RCS is re-drawn every frame (from coherent's own per-object distributions, N(-4, 4) / N(2, 4) dBsm;
            cars keep their per-object draw, as the old engine's cars keep 10 dBsm), instead of a fixed phase per
            scatterer (+ the -4 pi R / lambda path term) and one RCS draw per object
  noise     white noise added to the summed power after the FFT (old: sum over the 8 virtual channels of |complex
            Gaussian|^2), instead of complex windowed ADC noise added per channel before |.|^2. The noise power per
            channel and cell is coherent's (thermal 1 + ADC 20 dB below = 1.01; CARRADA's spec has no receiver
            response or range gain, so it is flat), so the expected noise power is unchanged; what changes is that
            noise no longer interferes with the signal and is no longer correlated across neighbouring cells by the
            windows
  objects   the old car / pedestrian / cyclist point models (carrada_sim.CarradaSimulator._car_outline and _returns:
            the 2-D outline with per-aspect renormalised RCS and scintillation N(0, 3) dB; the 5-point walker; the
            rider + frame + 2 x 8 rim points), instead of coherent's 3-D models. Placement, motion and per-object total
            RCS stay coherent's: the old models are driven by the coherent object's start, velocity and gait phase,
            and their RCS is shifted so the old nominal total equals the coherent object's total (person / rider: the
            old per-frame U(-10, 5) draw is cancelled, wheels keep their old offset to the old mean total, -2.5 dBsm;
            car: rcs_dbsm = the coherent total). Scatterers sit at the radar height (the old engine's 2-D geometry:
            3-D range = 2-D range, elevation 0) with purely radial velocity equal to the old line-of-sight velocity,
            and keep one fixed random phase each (as coherent's scatterers do)

RNG isolation: gen_sequence draws the static scene and the objects with the shared generator exactly as coherent
does, so the scene and every later shared draw (the render noise) are the step-2 coherent set's. The swapped piece
draws from a second generator (seed SWAP_SEED + the sequence seed). With engine=None the class reproduces the step-2
coherent set (scripts/rd_engine_check.py).

Sets are written in the step-2 format, size and seeds (src/rd_synth.py), under SIMS/current/carrada/coherent_engine/.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.rd_synth import (D, N_TRAIN_SEQ, N_VAL_SEQ, R, SEED0, SEQ_LEN, SIMS, RDCache as _RDCache, _coherent_cls,
                          _objects, real_input_stats)
from src.rd_tasks import N_FRAMES

ENGINES = ("temporal", "noise", "objects")
OUT = {f"eng_{e}": SIMS / f"current/carrada/coherent_engine/{e}/rd_task" for e in ENGINES}
SWAP_SEED = 1_000_000_000                              # as src/rd_swaps.py
CODE = ("src/rd_engine.py", "src/rd_synth.py", "src/coherent_sim.py", "src/carrada_sim.py")
RCS_DRAW = {"pedestrian": (-4.0, 4.0), "bicycle": (2.0, 4.0)}   # coherent CarradaSimulator._objects
OLD_SHARE_TORSO = 0.7                                  # carrada_sim._returns: share of the person's total
OLD_PERSON_MEAN_DBSM = -2.5                            # mean of TrackScenario.person_rcs_dbsm = U(-10, 5)


def engine_simulator(engine, seed, device=None):
    """The coherent simulator for one sequence seed with engine piece `engine` from the old engine (None: step-2
    coherent)."""
    from src import coherent_sim as cs
    from src.carrada_sim import CarradaSimulator as OldSim
    assert engine is None or engine in ENGINES, engine
    dev = torch.device("cuda") if device is None else device

    class EngineCoherent(_coherent_cls()):
        # ------------------------------------------------------- 3. objects
        def _old_object(self, o):
            """The old engine's description of coherent object o (carrada_sim.CarradaSimulator._object's dict), plus
            one fixed phase per old scatterer."""
            d = {"cls": o.class_id, "id": o.object_id, "x0": o.x0, "y0": o.y0, "vx": o.vx, "vy": o.vy,
                 "speed": o.speed_mps, "phase": o.gait_phase}
            if o.class_id == 3:
                d["car"] = self.old._car_outline(o.heading_rad)
                d["rcs_dbsm"] = o.total_rcs_dbsm
                n = d["car"]["ox"].numel()
            else:
                n = 5 if o.class_id == 1 else 5 + 3 + 16
            d["phase0"] = self.rnd2.u(0.0, cs.TAU, (n,))
            return d

        def _old_cloud(self, o, d, t):
            ret = self.old._returns(d, t)
            if ret is None:
                return cs.ScattererCloud.empty()
            px, py, v_app, rcs = ret
            if o.class_id == 3:                       # the visible faces, as _returns selects them
                cx, cy = d["x0"] + d["vx"] * t, d["y0"] + d["vy"] * t
                qx, qy = cx + d["car"]["ox"], cy + d["car"]["oy"]
                r = torch.sqrt(qx ** 2 + qy ** 2).clamp(min=1e-3)
                phase0 = d["phase0"][-(d["car"]["nx"] * qx + d["car"]["ny"] * qy) / r > 0]
            else:                                     # body (+ rider frame): cancel the per-frame U draw
                drawn = float(rcs[0]) - 10 * math.log10(OLD_SHARE_TORSO)
                body = 5 if o.class_id == 1 else 8
                rcs = rcs.clone()
                rcs[:body] += o.total_rcs_dbsm - drawn
                rcs[body:] += o.total_rcs_dbsm - OLD_PERSON_MEAN_DBSM
                phase0 = d["phase0"]
            n = px.numel()
            r = torch.sqrt(px ** 2 + py ** 2).clamp(min=1e-3)
            return cs.ScattererCloud(
                x=px.float(), y=py.float(), z=torch.full((n,), self.spec.radar_height_m),
                vx=(-v_app * px / r).float(), vy=(-v_app * py / r).float(), vz=torch.zeros(n),
                rcs_dbsm=rcs.float(), phase0=phase0.float(),
                object_id=torch.full((n,), o.object_id, dtype=torch.long),
                class_id=torch.full((n,), o.class_id, dtype=torch.long), is_static=torch.zeros(n, dtype=torch.bool))

        # --------------------------------------------------------- 2. noise
        def _noise_per_channel(self):
            """Coherent's expected noise power per channel and RD cell, by range row (render(): thermal through the
            receiver response and range gain, plus ADC noise)."""
            rr, cfg, cal = self.renderer, self.renderer.cfg, self.calibration
            thermal = cfg.thermal_noise_power_per_channel * float(cs.db_to_power(cal.thermal_noise_offset_db))
            below = cal.adc_noise_below_thermal_db if cal.adc_noise_below_thermal_db is not None \
                else cfg.adc_noise_below_thermal_db
            return (thermal * rr._receiver_gain * rr._range_gain + thermal * 10.0 ** (-below / 10.0)).cpu()

        def _render_power_noise(self, cloud, ego):
            signal = cs.db_to_power(self.signal_renderer.render(cloud, ego).double())
            z = torch.randn((self.spec.n_channels, self.spec.n_range, self.spec.n_doppler, 2), generator=self.g2)
            noise = (z.double() ** 2).sum((0, -1)) / 2 * self.noise_row[:, None].double()
            return (10 * torch.log10(signal + noise)).float()

        # ------------------------------------------------------------ sequence
        def gen_sequence(self):
            """CarradaSimulator.gen_sequence with the engine hooks; the shared-RNG draws are coherent's."""
            self._trajectory_rejections = 0
            static = self._static()
            objects = self._objects()
            if self.engine == "objects":
                old = [self._old_object(o) for o in objects]
            frames, labels = [], []
            for i in range(self.L):
                t = i * self.spec.frame_interval_s
                if self.engine == "temporal":
                    for o in objects:
                        if o.model in RCS_DRAW:
                            o.total_rcs_dbsm = float(self.rnd2.n(*RCS_DRAW[o.model]))
                if self.engine == "objects":
                    obj_clouds = [self._old_cloud(o, d, t) for o, d in zip(objects, old)]
                else:
                    obj_clouds = [cs.object_cloud(o, t, (0.0, 0.0)) for o in objects]
                cloud = cs.ScattererCloud.cat([static, *obj_clouds])
                if self.engine == "temporal":
                    cloud.phase0 = self.rnd2.u(0.0, cs.TAU, (cloud.n,))
                ego = cs.EgoState()
                if getattr(self, "trace", None) is not None:
                    self.trace.append({"cloud": cloud, "rng": self.rnd.g.get_state().clone(),
                                       "noise": "power_g2" if self.engine == "noise" else "complex_shared"})
                if self.engine == "noise":
                    frames.append(self._render_power_noise(cloud, ego))
                else:
                    frames.append(self.renderer.render(cloud, ego))
                labels.append(self._labels_for_frame(objects, obj_clouds, ego, self.sc.label_mode,
                                                     self.sc.label_snr_threshold_db, time_s=t))
            return {"x": torch.stack(frames), "labels": labels, "classes": [o.class_id for o in objects],
                    "meta": {"sensor": self.spec.name, "physics": "coherent", "engine": self.engine,
                             "trajectory_sampling_rejections": self._trajectory_rejections}}

    sim = EngineCoherent(spec=cs.CARRADA_SPEC, seq_len=SEQ_LEN, generator=torch.Generator().manual_seed(seed),
                         device=dev, calibration=cs.CalibrationProfile())
    sim.engine = engine
    sim.g2 = torch.Generator().manual_seed(SWAP_SEED + seed)
    sim.rnd2 = cs._Random(generator=sim.g2)
    if engine == "objects":
        sim.old = OldSim(device=torch.device("cpu"), generator=sim.g2)
    if engine == "noise":
        sim.signal_renderer = cs.CoherentRDRenderer(
            sim.spec, cs.RenderConfig(thermal_noise_power_per_channel=0.0), sim.calibration, device=dev,
            generator=sim.g2)                         # no noise: draws nothing
        sim.noise_row = sim._noise_per_channel()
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


def _engine_split(source, split):
    """rd_synth._sim_split with the engine simulator."""
    engine = source.removeprefix("eng_")
    n_seq = N_TRAIN_SEQ if split == "train" else N_VAL_SEQ
    rd = np.zeros((n_seq * SEQ_LEN, R, D), np.float32)
    keys, sample_idx, objs = [], [], []
    for i in range(n_seq):
        o = engine_simulator(engine, SEED0[split] + i).gen_sequence()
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
    """rd_synth.build for an engine source (same normalisation, file format and info.json fields)."""
    out = OUT[source]
    md5 = hashlib.md5(b"".join(Path(p).read_bytes() for p in CODE)).hexdigest()
    info_p = out / "info.json"
    if info_p.exists() and not force and json.loads(info_p.read_text()).get("code_md5") == md5:
        return out
    out.mkdir(parents=True, exist_ok=True)
    mu_r, sd_r = real_input_stats()
    parts = {s: _engine_split(source, s) for s in ("train", "val")}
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
