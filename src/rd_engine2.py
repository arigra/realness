"""Step 4d, engine follow-ups on CARRADA (pre-registration: docs/notes/rd_engine_prereg.md, section "Step 4d").

Built on src/rd_engine.py (imported, not changed: its md5 keys the step-4c sets):

  obj_ped / obj_cyc / obj_car   eng_objects with the old point model for ONE class only; the other classes keep
                                coherent's models. Every old object is still set up and stepped exactly as in
                                eng_objects (same second-generator draws), so the swapped class's scatterers are
                                eng_objects' and every other scatterer is coherent's.
  temporal_noise                coherent + old temporal (eng_temporal) + old noise (eng_noise). The temporal draws
                                come from eng_temporal's second generator and the noise from eng_noise's (two
                                generators, each seeded SWAP_SEED + the sequence seed), so the clouds and labels are
                                eng_temporal's and the noise realisations are eng_noise's.

The scene (shared generator) is coherent's in every set. Checks: scripts/rd_engine2_check.py.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src import rd_engine as E
from src.rd_synth import (D, N_TRAIN_SEQ, N_VAL_SEQ, R, SEED0, SEQ_LEN, SIMS, RDCache as _RDCache, _objects,
                          real_input_stats)
from src.rd_tasks import N_FRAMES

SETS = ("obj_ped", "obj_cyc", "obj_car", "temporal_noise")
OUT = {f"eng_{s}": SIMS / f"current/carrada/coherent_engine/{s}/rd_task" for s in SETS}
CODE = ("src/rd_engine2.py", *E.CODE)
OLD_CLASS = {"obj_ped": 1, "obj_cyc": 2, "obj_car": 3}


def engine2_simulator(name, seed, device=None, pieces=None):
    """Simulator for set `name` and one sequence seed. For temporal_noise, `pieces` (default {"temporal", "noise"})
    selects the old pieces: {"temporal"} reproduces eng_temporal, {"noise"} eng_noise (used by the checks)."""
    from src import coherent_sim as cs
    assert name in SETS, name
    if name in OLD_CLASS:
        sim = E.engine_simulator("objects", seed, device)
        keep = OLD_CLASS[name]

        class OneClass(type(sim)):
            def _old_cloud(self, o, d, t):
                old = super()._old_cloud(o, d, t)        # always stepped: eng_objects' second-generator draws
                return old if o.class_id == keep else cs.object_cloud(o, t, (0.0, 0.0))

        sim.__class__ = OneClass
        sim.variant = name
        return sim

    pieces = {"temporal", "noise"} if pieces is None else set(pieces)
    sim = E.engine_simulator("noise", seed, device)     # sets up the signal-only renderer and noise power
    sim.g3 = torch.Generator().manual_seed(E.SWAP_SEED + seed)   # noise stream (eng_noise's g2)

    class TemporalNoise(type(sim)):
        def _render_power_noise(self, cloud, ego):
            g2, self.g2 = self.g2, self.g3
            try:
                return super()._render_power_noise(cloud, ego)
            finally:
                self.g2 = g2

        def gen_sequence(self):
            """rd_engine's gen_sequence with both pieces on (temporal draws from g2, noise from g3)."""
            self._trajectory_rejections = 0
            static = self._static()
            objects = self._objects()
            frames, labels = [], []
            for i in range(self.L):
                t = i * self.spec.frame_interval_s
                if "temporal" in self.pieces:
                    for o in objects:
                        if o.model in E.RCS_DRAW:
                            o.total_rcs_dbsm = float(self.rnd2.n(*E.RCS_DRAW[o.model]))
                obj_clouds = [cs.object_cloud(o, t, (0.0, 0.0)) for o in objects]
                cloud = cs.ScattererCloud.cat([static, *obj_clouds])
                if "temporal" in self.pieces:
                    cloud.phase0 = self.rnd2.u(0.0, cs.TAU, (cloud.n,))
                ego = cs.EgoState()
                if getattr(self, "trace", None) is not None:
                    self.trace.append({"cloud": cloud, "rng": self.rnd.g.get_state().clone(),
                                       "noise": "power_g2" if "noise" in self.pieces else "complex_shared"})
                if "noise" in self.pieces:
                    frames.append(self._render_power_noise(cloud, ego))
                else:
                    frames.append(self.renderer.render(cloud, ego))
                labels.append(self._labels_for_frame(objects, obj_clouds, ego, self.sc.label_mode,
                                                     self.sc.label_snr_threshold_db, time_s=t))
            return {"x": torch.stack(frames), "labels": labels, "classes": [o.class_id for o in objects],
                    "meta": {"sensor": self.spec.name, "physics": "coherent", "engine": sorted(self.pieces),
                             "trajectory_sampling_rejections": self._trajectory_rejections}}

    sim.__class__ = TemporalNoise
    sim.pieces = pieces
    sim.variant = name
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
    name = source.removeprefix("eng_")
    n_seq = N_TRAIN_SEQ if split == "train" else N_VAL_SEQ
    rd = np.zeros((n_seq * SEQ_LEN, R, D), np.float32)
    keys, sample_idx, objs = [], [], []
    for i in range(n_seq):
        o = engine2_simulator(name, SEED0[split] + i).gen_sequence()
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
    """rd_synth.build for a step-4d source (same normalisation, file format and info.json fields)."""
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
