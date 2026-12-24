"""Gap ladder, two new sets (pre-registration: docs/notes/journal_batch_prereg.md, part d).

  real_bg_patch_all    step 7's real_scene_patch_all (src/rd_step7.py: the same real scenes, seeds, objects, labels
                       and matched real TRAIN patches for all three classes) pasted on step 8's REAL empty backgrounds
                       (src/rd_step8.py: the same 12-frame object-free real TRAIN window per sequence, BG_SEED + seed).
                       Everything in the map is real CARRADA input, so no standardisation is applied (it is already
                       in the real input's units); the simulator only decides where the patches go.
  real_patch_shuffled  real_scene_patch_all with the patch-to-object pairing shuffled: the same simulated backgrounds,
                       positions and pool of matched patches, but each class's patches are permuted across all objects
                       of the split (fixed generator), so a patch lands at another object's range and Doppler. Boxes
                       follow the pasted patch (its own box offsets around the new position), as in step 7.

src/rd_step5.py, rd_step7.py and rd_step8.py are imported, not changed (their sets stay keyed by their md5).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src import rd_step5 as S5
from src import rd_step7, rd_step8
from src.rd_synth import (D, N_TRAIN_SEQ, N_VAL_SEQ, R, SEED0, SEQ_LEN, SIMS, RDCache as _RDCache, _objects,
                          real_input_stats)
from src.rd_tasks import N_FRAMES, RDSplit, carrada_boxes, carrada_sequences

SETS = ("real_bg_patch_all", "real_patch_shuffled")
OUT = {s: SIMS / f"current/carrada/gap_ladder/{s}/rd_task" for s in SETS}
CODE = ("src/rd_gapladder.py", "src/rd_step8.py", *rd_step7.CODE)
CLASSES = (1, 2, 3)
SHUFFLE_SEED = {"train": 4_000_000_000, "val": 4_000_000_001}


class RDCache(_RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def bg_windows():
    """rd_step8.backgrounds()'s window list (12-frame real TRAIN windows with no labelled object), without its scale."""
    windows, start = [], 0
    for seq, frames in carrada_sequences("train"):
        boxes = carrada_boxes(seq)
        empty = np.array([len(boxes.get(f, ())) == 0 for f in frames])
        windows += [(seq, start + i) for i in range(len(frames) - SEQ_LEN + 1) if empty[i:i + SEQ_LEN].all()]
        start += len(frames)
    return windows


def _tracks(labels):
    """rd_step7._split: per pasted object, its frames and the matched-patch keys (mean range, circular mean Doppler)."""
    seen = {}
    for t, fl in enumerate(labels):
        for lab in fl:
            if lab["cls"] in CLASSES:
                seen.setdefault((lab["cls"], lab["id"]), []).append((t, lab))
    out = []
    for (cls, _), ls in seen.items():
        mr = float(np.mean([lab["range_bin"] for _, lab in ls]))
        md = float(np.angle(np.exp(2j * np.pi * np.array([lab["doppler_bin"] for _, lab in ls]) / D).mean())
                   * D / (2 * np.pi) % D)
        out.append((cls, ls, mr, md))
    return out


def _place(i, cls, ls, k, windows, pastes):
    for t, lab in ls:
        q = windows[cls][k]["frames"][t]
        r0, d0 = int(round(lab["range_bin"])), int(round(lab["doppler_bin"])) % D
        br1, bd1, br2, bd2 = q["box"]
        lab["box"] = [int(np.clip(r0 + br1, 0, R - 1)), int(np.clip(d0 + bd1, 0, D - 1)),
                      int(np.clip(r0 + br2, 0, R - 1)), int(np.clip(d0 + bd2, 0, D - 1))]
        pastes[cls].append((i * SEQ_LEN + t, k, t, r0, d0))


def _split(source, split, windows, real_rd, bgw):
    n_seq = N_TRAIN_SEQ if split == "train" else N_VAL_SEQ
    rd = np.zeros((n_seq * SEQ_LEN, R, D), np.float32)
    seqs, tracks, used_bg, dropped = [], [], [], 0
    for i in range(n_seq):
        seed = SEED0[split] + i
        sim = rd_step7.step7_simulator("real_scene_patch_all", seed)
        if source == "real_bg_patch_all":
            sim.renderer.render = lambda cloud, ego: torch.zeros(R, D)       # map comes from the real background
            g = torch.Generator().manual_seed(rd_step8.BG_SEED + seed)       # step 8's background draw
            w = int(torch.randint(len(bgw), (1,), generator=g))
            used_bg.append(bgw[w])
        o = sim.gen_sequence()
        dropped += o["meta"]["dropped_unsafe_label_objects"]
        if source == "real_bg_patch_all":
            rd[i * SEQ_LEN:(i + 1) * SEQ_LEN] = real_rd[bgw[w][1]:bgw[w][1] + SEQ_LEN]
        else:
            rd[i * SEQ_LEN:(i + 1) * SEQ_LEN] = o["x"].float().cpu().numpy()
        seqs.append(o["labels"])
        tracks += [(i, cls, ls, S5.choose(windows[cls], mr, md)) for cls, ls, mr, md in _tracks(o["labels"])]
        if i % 100 == 0:
            print(f"{source} {split}: {i}/{n_seq} sequences", flush=True)
    if source == "real_patch_shuffled":                                       # permute patches within each class
        rng = np.random.default_rng(SHUFFLE_SEED[split])
        for cls in CLASSES:
            idx = [j for j, tr in enumerate(tracks) if tr[1] == cls]
            ks = [tracks[j][3] for j in idx]
            perm = rng.permutation(len(ks))
            for j, p in zip(idx, perm):
                tracks[j] = (*tracks[j][:3], ks[p])
    pastes = {c: [] for c in CLASSES}
    for i, cls, ls, k in tracks:
        _place(i, cls, ls, k, windows, pastes)
    keys, sample_idx, objs = [], [], []
    for i, labels in enumerate(seqs):
        for t in range(N_FRAMES - 1, SEQ_LEN):
            sample_idx.append(i * SEQ_LEN + t)
            keys.append(f"{source}/{i:05d}/{t:02d}")
            objs.append(_objects(labels[t]))
    return rd, sample_idx, keys, objs, pastes, dropped, used_bg


def build(source, force=False):
    out, info_p = OUT[source], OUT[source] / "info.json"
    md5 = hashlib.md5(b"".join(Path(p).read_bytes() for p in CODE)).hexdigest()
    if info_p.exists() and not force and json.loads(info_p.read_text()).get("code_md5") == md5:
        return out
    out.mkdir(parents=True, exist_ok=True)
    mu_r, sd_r = real_input_stats()
    windows, real = {}, None
    for c in CLASSES:
        windows[c], real, _ = S5.real_windows(c)
    real_rd = RDSplit("carrada", "train").rd
    bgw = bg_windows()
    parts = {s: _split(source, s, windows, real_rd, bgw) for s in ("train", "val")}
    info = {"source": source, "seq_len": SEQ_LEN, "code_md5": md5, "real_train_input_mean": mu_r,
            "real_train_input_std": sd_r, "real_background_windows": len(bgw)}
    if source == "real_patch_shuffled":                                       # step 7's standardisation
        mu_s, sd_s = float(parts["train"][0].mean()), float(parts["train"][0].std())
        info.update({"source_train_mean": mu_s, "source_train_std": sd_s})
    for split, (rd, sample_idx, keys, objs, pastes, dropped, used_bg) in parts.items():
        if source == "real_patch_shuffled":
            rd = (rd - mu_s) / sd_s * sd_r + mu_r
        for c in CLASSES:
            S5.paste(rd, pastes[c], windows[c], real.rd)
            info[f"{split}_{rd_step7.NAME[c]}_pasted_frames"] = len(pastes[c])
        n_obj = np.array([len(o) for o in objs])
        flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, rd=rd.astype(np.float32), sample_idx=np.array(sample_idx), keys=np.array(keys), n_obj=n_obj,
                 objs=flat)
        tmp.rename(out / f"{split}.npz")
        bg = [s for s, _ in used_bg]
        info.update({f"{split}_input_mean": float(rd.mean()), f"{split}_input_std": float(rd.std()),
                     f"{split}_dropped_unsafe_label_objects": dropped,
                     f"{split}_backgrounds_by_recording": {s: bg.count(s) for s in sorted(set(bg))},
                     f"{split}_samples": len(sample_idx), f"{split}_objects": int(n_obj.sum()),
                     f"{split}_frames_with_objects": float((n_obj > 0).mean()),
                     f"{split}_objects_by_class": np.bincount(flat[:, 0], minlength=3).tolist()})
    info_p.write_text(json.dumps(info, indent=1))
    return out
