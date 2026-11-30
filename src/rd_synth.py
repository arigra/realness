"""Synthetic CARRADA training sets in the RD-task format (step 2, pre-registration: docs/notes/rd_truth_prereg.md).

Same file format as src/rd_tasks.py's real cache (rd, sample_idx, keys, n_obj, objs), same size as the real
CARRADA training split (8,016 five-frame samples), same 256 x 64 grid and orientation (row 0 near, Doppler bin 32
zero, approaching above).

Sources
- coherent (the new simulator, src/coherent_sim.py, as delivered), spec (src/carrada_sim.py), tuned (src/tuned.py
  with results/tuning/best.json's CARRADA switches): each renders 1,002 sequences of 12 frames from its own scene
  model (seeds SEED0 + i), giving 1,002 x 8 = 8,016 samples; the monitoring val set is 100 more sequences.
- blobs (no physics): the real training split's sequences and frames, each real box drawn as a Gaussian blob
  (peak BLOB_PEAK over unit white noise, sigma = box size / 4 per axis) at its centre; boxes = the real boxes.
  Its monitoring val set: the same frames with new noise, every 10th sample (802 samples).

Boxes (the simulators give only a label point): the inclusive bounding box of the RD cells where the object's own
return is above the noise floor, as CARRADA's boxes enclose the RD cells found on an object. Per scatterer with
peak-cell SNR s >= 0 dB (the simulator's own SNR; the strongest scatterer if none is), the cells up to k cells
away along each axis count, k = the largest offset whose leakage through that simulator's window (envelope over
sub-bin tone positions, exact windowed-DFT response) keeps s + leakage >= 0 dB; the box is the union. Range and
Doppler are treated separately (separable windows); interference between scatterers is ignored. Doppler is not
wrapped (clipped to the grid), as CARRADA's labels. Which objects get a box is the simulator's own label decision.

Input scale: each source is standardised by the mean/std of its own training frames (dB), then mapped to the
mean/std of the real training input (the gate's MVRSS-normalised maps), as every realness study normalised each
source by its own statistics. Only these two real numbers enter the synthetic data.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.rd_tasks import N_FRAMES, RDSplit, carrada_boxes, carrada_sequences

SIMS = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations")
OUT = {"coherent": SIMS / "current/carrada/coherent/rd_task", "spec": SIMS / "older/carrada/spec/rd_task",
       "tuned": SIMS / "older/carrada/tuned_best/rd_task", "blobs": SIMS / "current/carrada/blobs/rd_task"}
SEQ_LEN, N_TRAIN_SEQ, N_VAL_SEQ = 12, 1002, 100
SEED0 = {"train": 30_000_000, "val": 31_000_000}
BLOB_PEAK = 6.0
R, D = 256, 64
CODE = ("src/rd_synth.py", "src/coherent_sim.py", "src/carrada_sim.py", "src/tuned.py", "results/tuning/carrada.json",
        "results/tuning/best.json")


_LEAK = {}


def _leak_db(n, kind):
    """Leakage envelope of a window: for offsets 0..n/2 cells, the largest response (dB re a peak-cell tone) over
    sub-bin tone positions."""
    if (n, kind) not in _LEAK:
        from src.coherent_sim import window_dft_response
        frac = torch.linspace(-0.5, 0.5, 41)
        resp = [float(window_dft_response(k + frac, n, kind).abs().max()) for k in range(n // 2 + 1)]
        _LEAK[(n, kind)] = 20 * np.log10(np.maximum(resp, 1e-12))
    return _LEAK[(n, kind)]


def _reach(snr_db, n, kind):
    """Per scatterer: how many cells away its return stays >= 0 dB."""
    ok = np.asarray(snr_db, float)[:, None] + _leak_db(n, kind)[None, :] >= 0
    return np.where(ok, np.arange(ok.shape[1])[None, :], 0).max(1)


def spread_box(r_bins, d_bins, snr_db, windows):
    """Box of the cells above the noise floor; see the module docstring. windows = (range kind, Doppler kind)."""
    snr_db = np.asarray(snr_db, float)
    keep = snr_db >= 0.0
    if not keep.any():
        keep = snr_db == snr_db.max()
    rc = np.floor(np.asarray(r_bins, float)[keep] + 0.5)
    dc = np.floor(np.asarray(d_bins, float)[keep] + 0.5)
    kr, kd = _reach(snr_db[keep], R, windows[0]), _reach(snr_db[keep], D, windows[1])
    return [int(np.clip((rc - kr).min(), 0, R - 1)), int(np.clip((dc - kd).min(), 0, D - 1)),
            int(np.clip((rc + kr).max(), 0, R - 1)), int(np.clip((dc + kd).max(), 0, D - 1))]


# ------------------------------------------------------------- simulators with boxes

def _coherent_cls():
    from src import coherent_sim as cs

    class CoherentBoxes(cs.CarradaSimulator):
        def _labels_for_frame(self, objects, clouds, ego, mode, snr_threshold_db=0.0, moving_only=False,
                              time_s=0.0):
            labels = super()._labels_for_frame(objects, clouds, ego, mode, snr_threshold_db, moving_only, time_s)
            by_id = {o.object_id: c for o, c in zip(objects, clouds)}
            for lab in labels:
                lab["box"] = self._box(by_id[lab["id"]], ego, snr_threshold_db)
            return labels

        def _box(self, cloud, ego, thr):
            """Same visibility and SNR as the simulator's own _labels_for_frame."""
            spec = self.spec
            rng, az, el, v_app, xr, yr = self.renderer._transform(cloud, ego)
            horizontal = torch.sqrt(xr.square() + yr.square())
            valid = (rng >= spec.range_res_m * 0.5) & (rng < spec.max_range_m) & (az.abs() < math.pi / 2.0)
            rng, az, el, v_app, horizontal = rng[valid], az[valid], el[valid], v_app[valid], horizontal[valid]
            rcs, static = cloud.rcs_dbsm[valid], cloud.is_static[valid]
            pre = (spec.ref_snr_db + (rcs - spec.ref_rcs_dbsm) - 40.0 * torch.log10(rng / spec.ref_range_m)
                   + self.renderer._beam_gain_db(az, el)
                   + torch.where(static, torch.tensor(self.calibration.static_offset_db),
                                 torch.tensor(self.calibration.target_offset_db)))
            snr = self.renderer.output_snr_db(pre, rng / spec.range_res_m) - thr
            r_bins = (horizontal / spec.range_res_m).cpu().numpy()
            d_bins = (spec.zero_doppler_bin + spec.approaching_bin_sign * v_app / spec.velocity_res_mps).cpu().numpy()
            return spread_box(r_bins, d_bins, snr.cpu().numpy(), (spec.range_window, spec.doppler_window))

    return CoherentBoxes


class TrackBoxes:
    """Mixin for src/carrada_sim.CarradaSimulator and its tuned subclass: a box per labelled object."""

    def _snr_db(self, px, py, rcs):          # as src/tuned.py: SNR of each scatterer in its peak cell
        from src.carrada_sim import _power_db
        spec, sc = self.spec, self.sc
        rng, az = torch.sqrt(px ** 2 + py ** 2), torch.atan2(px, py)
        dep = torch.rad2deg(torch.atan2(torch.tensor(sc.radar_height_m), rng))
        return (_power_db(rcs, rng, spec) - 24.0 * (dep / sc.elevation_beam_deg) ** 2
                + 10 * sc.azimuth_pattern_power * torch.log10(torch.cos(az).abs().clamp(min=1e-3)))

    def _label(self, o, t, px, py, v_app, rcs):
        lab = super()._label(o, t, px, py, v_app, rcs)
        if lab is not None:
            spec = self.spec
            r_bins = (torch.sqrt(px ** 2 + py ** 2) / spec.range_res_m).numpy()
            d_bins = (spec.zero_doppler + v_app / spec.velocity_res_mps).numpy()
            self._boxes[(o["id"], round(t * 1000))] = spread_box(r_bins, d_bins, self._snr_db(px, py, rcs).numpy(),
                                                                 self.box_windows)
        return lab

    def gen_sequence(self):
        self._boxes = {}
        out = super().gen_sequence()
        for l, fl in enumerate(out["labels"]):
            for lab in fl:
                lab["box"] = self._boxes[(lab["id"], round(l * self.spec.frame_interval_s * 1000))]
        return out


def make_simulator(source, seed):
    g = torch.Generator().manual_seed(seed)
    if source == "coherent":
        return _coherent_cls()(seq_len=SEQ_LEN, generator=g, device=torch.device("cuda"))
    if source == "spec":
        from src.carrada_sim import CarradaSimulator
        sim = type("SpecBoxes", (TrackBoxes, CarradaSimulator), {})(seq_len=SEQ_LEN, generator=g,
                                                                   device=torch.device("cuda"))
        sim.box_windows = ("hamming", "hamming")          # src/carrada_sim.py: src.radar.window defaults
        return sim
    if source == "tuned":
        from src.tuned import simulator
        best = tuple(json.loads(Path("results/tuning/best.json").read_text())["carrada"])
        sim = simulator("carrada", best, g, torch.device("cuda"), mixin=TrackBoxes, seq_len=SEQ_LEN)
        sim.box_windows = ("hann", "none") if "processing" in best else ("hamming", "hamming")
        return sim
    raise ValueError(source)


def _objects(frame_labels):
    rows = [[int(lab["cls"]) - 1, *lab["box"]] for lab in frame_labels]
    return np.array(rows, dtype=np.int64).reshape(-1, 5)


# ------------------------------------------------------------- builders

def _sim_split(source, split):
    n_seq = N_TRAIN_SEQ if split == "train" else N_VAL_SEQ
    rd = np.zeros((n_seq * SEQ_LEN, R, D), np.float32)
    keys, sample_idx, objs = [], [], []
    for i in range(n_seq):
        o = make_simulator(source, SEED0[split] + i).gen_sequence()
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


def _blob_frame(boxes, g):
    x = g.standard_normal((R, D)).astype(np.float32)
    rr, dd = np.arange(R)[:, None], np.arange(D)[None, :]
    for _, r1, d1, r2, d2 in boxes:
        cr, cd = (r1 + r2) / 2, (d1 + d2) / 2
        sr, sd = max(0.5, (r2 - r1 + 1) / 4), max(0.5, (d2 - d1 + 1) / 4)
        x += BLOB_PEAK * np.exp(-((rr - cr) ** 2 / (2 * sr ** 2) + (dd - cd) ** 2 / (2 * sd ** 2))).astype(np.float32)
    return x


def _blobs_split(split):
    """train: the real training split's structure and boxes; val: new noise, every 10th sample."""
    g = np.random.default_rng(SEED0[split])
    rd, keys, sample_idx, objs = [], [], [], []
    for seq, frames in carrada_sequences("train"):
        boxes = carrada_boxes(seq)
        empty = np.zeros((0, 5), np.int64)
        start = len(rd)
        for f in frames:
            rd.append(_blob_frame(boxes.get(f, empty), g))
        for i in range(N_FRAMES - 1, len(frames)):
            sample_idx.append(start + i)
            keys.append(f"blobs/{seq}/{frames[i]}")
            objs.append(boxes.get(frames[i], empty))
    keep = slice(None) if split == "train" else slice(None, None, 10)
    return np.stack(rd), sample_idx[keep], keys[keep], objs[keep]


class RDCache(RDSplit):
    """A synthetic set (train.npz / val.npz written by build) with RDSplit's interface."""

    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def real_input_stats():
    """Mean/std of the real training input (MVRSS-normalised RD frames of the gate's train cache)."""
    rd = RDSplit("carrada", "train").rd
    return float(rd.mean()), float(rd.std())


def build(source, force=False):
    out = OUT[source]
    md5 = hashlib.md5(b"".join(Path(p).read_bytes() for p in CODE)).hexdigest()
    info_p = out / "info.json"
    if info_p.exists() and not force and json.loads(info_p.read_text()).get("code_md5") == md5:
        return out
    out.mkdir(parents=True, exist_ok=True)
    mu_r, sd_r = real_input_stats()
    parts = {s: (_blobs_split(s) if source == "blobs" else _sim_split(source, s)) for s in ("train", "val")}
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
