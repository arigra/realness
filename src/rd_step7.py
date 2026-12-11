"""Step 7 (pre-registration: docs/notes/rd_step7_prereg.md): is step 6's pedestrian drop a shortcut "real-looking =
car/cyclist"? Two sets, both with step 6's REAL scenes (src/rd_step6.py: the gate's real TRAIN labels, scene
sampling, object placement and seeds unchanged, so all three sets have the same scenes and objects):

  real_scene_simobj      the simulator's OWN object models for every class, nothing pasted
  real_scene_patch_all   real TRAIN patches for ALL three classes (pedestrians too), as step 6 does for cars and
                         cyclists (src/rd_step5.py: windows, matching, paste, real boxes)

src/rd_step6.py and src/rd_step5.py are imported, not changed (step 6's set stays keyed by its own md5).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src import rd_step5 as S5
from src import rd_swaps
from src.rd_step6 import scene_table
from src.rd_synth import (D, N_TRAIN_SEQ, N_VAL_SEQ, R, SEED0, SEQ_LEN, SIMS, RDCache as _RDCache, _objects,
                          real_input_stats)
from src.rd_tasks import N_FRAMES

PASTE = {"real_scene_simobj": (), "real_scene_patch_all": (1, 2, 3)}   # simulator class ids (1 ped, 2 cyc, 3 car)
SETS = tuple(PASTE)
OUT = {s: SIMS / f"current/carrada/coherent_step7/{s}/rd_task" for s in SETS}
CODE = ("src/rd_step7.py", "src/rd_step6.py", "src/rd_step5.py", "src/rd_swaps.py", "src/rd_synth.py",
        "src/coherent_sim.py", "src/rd_tasks.py")
NAME = {1: "pedestrian", 2: "cyclist", 3: "car"}


class RDCache(_RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def step7_simulator(source, seed, device=None):
    """rd_step6.step6_simulator with the pasted classes PASTE[source] (removed from the render)."""
    from src import coherent_sim as cs
    paste = PASTE[source]
    sim = rd_swaps.swap_simulator("scenes", seed, device)
    scenes = scene_table()

    class RealScene(type(sim)):
        def _label_scene_objects(self):
            shared, self.rnd = self.rnd, self.rnd2
            try:
                scene = scenes[int(self.rnd.randint(len(scenes)))]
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

        def gen_sequence(self):
            self._trajectory_rejections = 0
            self.dropped_unsafe = 0
            static = self._static()
            self._objects()                               # coherent's shared-RNG draws, discarded (as the swap)
            objects = self._label_scene_objects()
            frames, labels = [], []
            for i in range(self.L):
                t = i * self.spec.frame_interval_s
                obj_clouds = [cs.object_cloud(o, t, (0.0, 0.0)) for o in objects]
                shown = [c for o, c in zip(objects, obj_clouds) if o.class_id not in paste]
                ego = self._ego()
                frames.append(self.renderer.render(cs.ScattererCloud.cat([static, *shown]), ego))
                labels.append(self._labels_for_frame(objects, obj_clouds, ego, self.sc.label_mode,
                                                     self.sc.label_snr_threshold_db, time_s=t))
            return {"x": torch.stack(frames), "labels": labels, "classes": [o.class_id for o in objects],
                    "meta": {"sensor": self.spec.name, "physics": "coherent", "step7": source,
                             "trajectory_sampling_rejections": self._trajectory_rejections,
                             "dropped_unsafe_label_objects": self.dropped_unsafe}}

    sim.__class__ = RealScene
    return sim


def _split(source, split, windows):
    paste = PASTE[source]
    n_seq = N_TRAIN_SEQ if split == "train" else N_VAL_SEQ
    rd = np.zeros((n_seq * SEQ_LEN, R, D), np.float32)
    keys, sample_idx, objs, pastes, dropped = [], [], [], {c: [] for c in paste}, 0
    for i in range(n_seq):
        sim = step7_simulator(source, SEED0[split] + i)
        o = sim.gen_sequence()
        dropped += o["meta"]["dropped_unsafe_label_objects"]
        rd[i * SEQ_LEN:(i + 1) * SEQ_LEN] = o["x"].float().cpu().numpy()
        seen = {}
        for t, fl in enumerate(o["labels"]):
            for lab in fl:
                if lab["cls"] in paste:
                    seen.setdefault((lab["cls"], lab["id"]), []).append((t, lab))
        for (cls, _), ls in seen.items():
            mr = float(np.mean([lab["range_bin"] for _, lab in ls]))
            md = float(np.angle(np.exp(2j * np.pi * np.array([lab["doppler_bin"] for _, lab in ls]) / D).mean())
                       * D / (2 * np.pi) % D)
            k = S5.choose(windows[cls], mr, md)
            for t, lab in ls:
                q = windows[cls][k]["frames"][t]
                r0, d0 = int(round(lab["range_bin"])), int(round(lab["doppler_bin"])) % D
                br1, bd1, br2, bd2 = q["box"]
                lab["box"] = [int(np.clip(r0 + br1, 0, R - 1)), int(np.clip(d0 + bd1, 0, D - 1)),
                              int(np.clip(r0 + br2, 0, R - 1)), int(np.clip(d0 + bd2, 0, D - 1))]
                pastes[cls].append((i * SEQ_LEN + t, k, t, r0, d0))
        for t in range(N_FRAMES - 1, SEQ_LEN):
            sample_idx.append(i * SEQ_LEN + t)
            keys.append(f"{source}/{i:05d}/{t:02d}")
            objs.append(_objects(o["labels"][t]))
        if i % 100 == 0:
            print(f"{source} {split}: {i}/{n_seq} sequences", flush=True)
    return rd, sample_idx, keys, objs, pastes, dropped


def build(source, force=False):
    """rd_step6.build for any set of pasted classes (none: plain real-scene coherent)."""
    out = OUT[source]
    md5 = hashlib.md5(b"".join(Path(p).read_bytes() for p in CODE)).hexdigest()
    info_p = out / "info.json"
    if info_p.exists() and not force and json.loads(info_p.read_text()).get("code_md5") == md5:
        return out
    out.mkdir(parents=True, exist_ok=True)
    mu_r, sd_r = real_input_stats()
    windows, wstats, real = {}, {}, None
    for c in PASTE[source]:
        windows[c], real, wstats[c] = S5.real_windows(c)
    parts = {s: _split(source, s, windows) for s in ("train", "val")}
    mu_s, sd_s = float(parts["train"][0].mean()), float(parts["train"][0].std())
    info = {"source": source, "seq_len": SEQ_LEN, "code_md5": md5, "pasted_classes": [NAME[c] for c in PASTE[source]],
            "source_train_mean": mu_s, "source_train_std": sd_s, "real_train_input_mean": mu_r,
            "real_train_input_std": sd_r,
            "real_windows": {NAME[c]: {**wstats[c], "usable": len(windows[c])} for c in PASTE[source]}}
    for split, (rd, sample_idx, keys, objs, pastes, dropped) in parts.items():
        rd = (rd - mu_s) / sd_s * sd_r + mu_r
        info[f"{split}_dropped_unsafe_label_objects"] = dropped
        for c in PASTE[source]:
            used = S5.paste(rd, pastes[c], windows[c], real.rd)
            info[f"{split}_{NAME[c]}_pasted_frames"] = len(pastes[c])
            info[f"{split}_{NAME[c]}_real_windows_used"] = len(used)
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
