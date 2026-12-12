"""Step 8 (pre-registration: docs/notes/rd_step8_prereg.md): the simulator's own objects on REAL empty backgrounds.

  real_bg_simobj   step 7's real_scene_simobj (src/rd_step7.py: real scenes, coherent's object models for all three
                   classes, same seeds, so the same scenes, objects and labels), with the simulated background (static
                   scene + noise) replaced by a real one.

Background. 12 consecutive real CARRADA TRAIN frames of one recording, none of which has a labelled object (any such
window, drawn uniformly by a separate generator, BG_SEED + sequence seed; train and monitoring val alike). Frame i of
the window is the background of frame i.

Scale. Every simulated set is standardised to the real input's mean and std. For step 7's real_scene_simobj this maps
simulated dB to the input as x = (dB - mu_s) / sd_s * sd_r + mu_r (constants in its info.json); in real dB it stretches
simulated contrast by ~1.44. To change ONLY the background, the same map is used here: the real background is taken
to simulated dB with its inverse, the objects are added there, and the result is mapped back. So cells without an
object keep the real values, and objects keep the contrast the detector saw in step 7.

Adding the objects, per range-Doppler cell, as fields (the simulator's 8 channels):
    P = sum over channels of |b_c + g_r s_c|^2 ,  out = 10 log10 P
  s_c  the simulator's noise-free object field (its own renderer functions; no ground, no poles, no noise);
  b_c  a background field with the background cell's power, sum |b_c|^2 = 10^(dB / 10), and random phases and channel
       shares (real phases are not published);
  g_r  the gain that keeps the simulator's signal-to-noise ratio on the real noise floor:
       g_r^2 = 10^((F_r - F_sim) / 10), F_r = the window's median at range row r over the cells more than 4 Doppler bins
       from zero, F_sim = the simulator's median noise level.
Nothing is fitted: no object property is compared with real objects.
"""
import functools
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from src import rd_step7
from src.rd_synth import (D, N_TRAIN_SEQ, N_VAL_SEQ, R, SEED0, SEQ_LEN, SIMS, RDCache as _RDCache, _objects)
from src.rd_tasks import N_FRAMES, RDSplit, carrada_boxes, carrada_sequences

SETS = ("real_bg_simobj",)
OUT = {s: SIMS / f"current/carrada/coherent_step8/{s}/rd_task" for s in SETS}
CODE = ("src/rd_step8.py", *rd_step7.CODE)
BG_SEED = 2_000_000_000
OFF_ZERO = np.abs(np.arange(D) - 32) > 4


class RDCache(_RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


@functools.lru_cache(maxsize=1)
def scale():
    """(slope, offset) of step 7's real_scene_simobj standardisation: input = slope * simulated dB + offset."""
    i = json.loads((rd_step7.build("real_scene_simobj") / "info.json").read_text())
    k = i["real_train_input_std"] / i["source_train_std"]
    return k, i["real_train_input_mean"] - k * i["source_train_mean"]


@functools.lru_cache(maxsize=1)
def backgrounds():
    """(real TRAIN frames in simulated dB, [(sequence, index of the window's first frame)]) for every 12-frame window with no
    labelled object in any frame."""
    k, c = scale()
    rd = (RDSplit("carrada", "train").rd - c) / k
    windows, start = [], 0
    for seq, frames in carrada_sequences("train"):
        boxes = carrada_boxes(seq)
        empty = np.array([len(boxes.get(f, ())) == 0 for f in frames])
        windows += [(seq, start + i) for i in range(len(frames) - SEQ_LEN + 1) if empty[i:i + SEQ_LEN].all()]
        start += len(frames)
    assert start == len(rd), (start, len(rd))
    return rd, windows


def object_field(renderer, cloud, ego):
    """(channels, R, D) noise-free complex field of the cloud, as CoherentRDRenderer.render accumulates it."""
    spec = renderer.spec
    assert spec.tx_scheme == "tdm" and bool((renderer._range_gain == 1).all())
    s = torch.zeros((spec.n_channels, R, D), dtype=torch.complex64, device=renderer.device)
    if cloud.n:
        rb, db, az, amp, phase = renderer._effective_returns(cloud, ego)
        for a in range(0, rb.numel(), renderer.cfg.batch_size):
            sl = slice(a, a + renderer.cfg.batch_size)
            renderer._add_batch(s, rb[sl], db[sl], az[sl], amp[sl], phase[sl], renderer._virtual_positions,
                                renderer._virtual_gain, renderer._virtual_phase)
    return s


def sim_floor_db(renderer):
    """Median of the simulator's noise-only cell: 8 channels of (thermal + ADC) power, Gamma median."""
    c = renderer.spec.n_channels
    p = renderer.cfg.thermal_noise_power_per_channel * (1 + 10 ** (-renderer.cfg.adc_noise_below_thermal_db / 10))
    return 10 * math.log10(c * p * (1 - 1 / (9 * c)) ** 3)


def step8_sequence(seed, device=None):
    """One sequence: step 7's real_scene_simobj sequence with the render replaced (same objects, same labels)."""
    from src import coherent_sim as cs
    sim = rd_step7.step7_simulator("real_scene_simobj", seed, device)
    rd, windows = backgrounds()
    g = torch.Generator().manual_seed(BG_SEED + seed)
    w = int(torch.randint(len(windows), (1,), generator=g))
    bg = rd[windows[w][1]:windows[w][1] + SEQ_LEN]
    floor = np.median(bg[:, :, OFF_ZERO], axis=(0, 2))                         # dB per range row
    rend = sim.renderer
    gain = torch.as_tensor(10 ** ((floor - sim_floor_db(rend)) / 20), dtype=torch.float32, device=rend.device)
    draw_static, n_ch, frame = sim._static, rend.spec.n_channels, iter(range(SEQ_LEN))

    def no_static():
        draw_static()                                                         # keep step 7's draws
        return cs.ScattererCloud.empty()

    def render(cloud, ego):
        z = torch.view_as_complex(torch.randn((n_ch, R, D, 2), generator=g)).to(rend.device)
        z = z / z.abs().square().sum(0).sqrt()
        b = z * torch.as_tensor(10 ** (bg[next(frame)] / 20), dtype=torch.float32, device=rend.device)
        p = (b + gain[None, :, None] * object_field(rend, cloud, ego)).abs().square().sum(0)
        return (10 * torch.log10(p)).cpu()

    sim._static, rend.render = no_static, render
    out = sim.gen_sequence()
    out["meta"]["background"] = windows[w]
    return out


def _split(source, split):
    n_seq = N_TRAIN_SEQ if split == "train" else N_VAL_SEQ
    rd = np.zeros((n_seq * SEQ_LEN, R, D), np.float32)
    keys, sample_idx, objs, dropped, used = [], [], [], 0, []
    for i in range(n_seq):
        o = step8_sequence(SEED0[split] + i)
        dropped += o["meta"]["dropped_unsafe_label_objects"]
        used.append(o["meta"]["background"])
        rd[i * SEQ_LEN:(i + 1) * SEQ_LEN] = o["x"].numpy()
        for t in range(N_FRAMES - 1, SEQ_LEN):
            sample_idx.append(i * SEQ_LEN + t)
            keys.append(f"{source}/{i:05d}/{t:02d}")
            objs.append(_objects(o["labels"][t]))
        if i % 100 == 0:
            print(f"{source} {split}: {i}/{n_seq} sequences", flush=True)
    return rd, sample_idx, keys, objs, dropped, used


def build(source, force=False):
    out, info_p = OUT[source], OUT[source] / "info.json"
    md5 = hashlib.md5(b"".join(Path(p).read_bytes() for p in CODE)).hexdigest()
    if info_p.exists() and not force and json.loads(info_p.read_text()).get("code_md5") == md5:
        return out
    out.mkdir(parents=True, exist_ok=True)
    k, c = scale()
    info = {"source": source, "seq_len": SEQ_LEN, "code_md5": md5, "input_slope_offset": [k, c],
            "real_background_windows": len(backgrounds()[1])}
    for split in ("train", "val"):
        rd, sample_idx, keys, objs, dropped, used = _split(source, split)
        rd = (rd * k + c).astype(np.float32)
        n_obj = np.array([len(o) for o in objs])
        flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, rd=rd, sample_idx=np.array(sample_idx), keys=np.array(keys), n_obj=n_obj, objs=flat)
        tmp.rename(out / f"{split}.npz")
        seqs = [s for s, _ in used]
        info.update({f"{split}_input_mean": float(rd.mean()), f"{split}_input_std": float(rd.std()),
                     f"{split}_dropped_unsafe_label_objects": dropped,
                     f"{split}_backgrounds_by_recording": {s: seqs.count(s) for s in sorted(set(seqs))},
                     f"{split}_samples": len(sample_idx), f"{split}_objects": int(n_obj.sum()),
                     f"{split}_frames_with_objects": float((n_obj > 0).mean()),
                     f"{split}_objects_by_class": np.bincount(flat[:, 0], minlength=3).tolist()})
    info_p.write_text(json.dumps(info, indent=1))
    return out
