"""RD-only task: range-Doppler inputs and labels projected to RD objects.

Pre-registration: docs/notes/rd_gate_prereg.md. Step 1 (the gate) uses CARRADA only; RADDet and RADIal
projections are added in their own phases (open items listed in the pre-registration).

An RD object is one row [cls, r1, d1, r2, d2]: class index (0-based) and an inclusive box in RD cells.
Its centre is ((r1 + r2) / 2, (d1 + d2) / 2).

CARRADA
- Grid 256 range x 64 Doppler (0.195 m, 0.42 m/s); classes pedestrian, cyclist, car (CARRADA labels 1, 2, 3).
- Labels: <seq>/annotations/box/range_doppler_light.json, boxes [r1, d1, r2, d2] inclusive, used as they are.
  Doppler is not wrapped: annotations (and the dense masks TMVA-Net learnt) are clipped at the edges.
- Samples: exactly MVRSS's (TMVA-Net's) frames: every frame of light_dataset_frame_oriented.json minus the first
  4 of each sequence; input = frames t-4..t of range_doppler_processed, normalised as MVRSS does
  ('tvt': (x - min) / (max - min) with rd_stats_all.json).
"""
import json
from pathlib import Path

import numpy as np

CARRADA = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/real data/Carrada")
CACHE = Path(__file__).resolve().parents[1] / "data" / "rd_gate" / "cache"
CARRADA_CLASSES = ("pedestrian", "cyclist", "car")
N_FRAMES = 5
N_RANGE, N_DOPPLER = 256, 64
SPLITS = {"train": "Train", "val": "Validation", "test": "Test"}


def carrada_norm():
    """MVRSS 'tvt' normalisation constants for RD (identical to MVRSS's config_files/rd_stats_all.json)."""
    s = json.loads((CARRADA / "rd_stats_all.json").read_text())
    return float(s["min_val"]), float(s["max_val"])


def carrada_sequences(split):
    """Sequence names of a split, in MVRSS's order, with their frame names."""
    frames = json.loads((CARRADA / "light_dataset_frame_oriented.json").read_text())
    ref = json.loads((CARRADA / "data_seq_ref.json").read_text())
    return [(s, f) for s, f in frames.items() if ref[s]["split"] == SPLITS[split]]


def carrada_boxes(seq):
    """{frame name: (m, 5) int array [cls, r1, d1, r2, d2]} for one sequence (cls 0-based)."""
    raw = json.loads((CARRADA / seq / "annotations" / "box" / "range_doppler_light.json").read_text())
    out = {}
    for frame, v in raw.items():
        rows = [[int(c) - 1, *map(int, b)] for b, c in zip(v["boxes"], v["labels"])]
        out[frame] = np.array(rows, dtype=np.int64).reshape(-1, 5)
    return out


def build_carrada_cache(split, force=False):
    """One .npz per split: every frame of the split's sequences (normalised RD, float32), and per sample
    (MVRSS frame t) the index of frame t in that array plus its objects. Returns the path."""
    path = CACHE / f"carrada_{split}.npz"
    if path.exists() and not force:
        return path
    lo, hi = carrada_norm()
    rd, sample_idx, keys, objs = [], [], [], []
    for seq, frames in carrada_sequences(split):
        assert frames == [f"{i:06d}" for i in range(len(frames))], f"{seq}: frames are not 0..n-1"
        boxes = carrada_boxes(seq)
        start = len(rd)
        for f in frames:
            x = np.load(CARRADA / seq / "range_doppler_processed" / f"{f}.npy")
            rd.append(((x - lo) / (hi - lo)).astype(np.float32))
        for i in range(N_FRAMES - 1, len(frames)):
            sample_idx.append(start + i)
            keys.append(f"{seq}/{frames[i]}")
            objs.append(boxes.get(frames[i], np.zeros((0, 5), np.int64)))
    n_obj = np.array([len(o) for o in objs])
    flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, rd=np.stack(rd), sample_idx=np.array(sample_idx), keys=np.array(keys),
             n_obj=n_obj, objs=flat)
    tmp.rename(path)
    return path


class RDSplit:
    """A split held in memory: rd (F, R, D) frames, samples = frame t indices, objects per sample."""

    def __init__(self, dataset, split):
        assert dataset == "carrada", "only CARRADA is wired for the gate"
        z = np.load(build_carrada_cache(split))
        self.dataset, self.split = dataset, split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = CARRADA_CLASSES
        self.n_doppler_wrap = None   # CARRADA labels are clipped, not wrapped

    def __len__(self):
        return len(self.sample_idx)

    def stack(self, i):
        """(N_FRAMES, R, D) input of sample i, oldest frame first."""
        t = self.sample_idx[i]
        return self.rd[t - N_FRAMES + 1:t + 1]

    def padded_objects(self, max_obj=None):
        """(N, M, 5) objects padded with cls = -1."""
        m = max_obj or max(1, max(len(o) for o in self.objects))
        out = np.full((len(self), m, 5), -1, dtype=np.int64)
        for i, o in enumerate(self.objects):
            out[i, :len(o)] = o[:m]
        return out
