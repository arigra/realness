"""real_n50 (docs/notes/rd_gen_n50_prereg.md): the baseline for gen_n50, the realness detector trained on ONLY the 50 real
train sequences the 50-sequence DiT (carrada_ft50_p16) was fine-tuned on (radSeq data/carrada_seq_n50: 8-frame
windows). The real maps and boxes are the realness real cache's (MVRSS-normalised range_doppler_processed, CARRADA
boxes), not radSeq's. Samples: frames t = 4..7 of each window (5-frame stacks inside the window, as gen_n50), 200
samples, each repeated to 8,016 so training takes the same 50,000 steps as every truth run. Monitoring val: the first
100 windows of radSeq's real val list (the detector's real val is scored separately, as always).

    python scripts/rd_real_n50.py [--n N]      (N = 25, 50, 100, 250: radSeq data/carrada_seq_n<N>, nested subsets)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
RADSEQ = Path("/truenas/home/arigra/permuter/ariGranevich/radSeq")
sys.path.insert(0, str(REPO))
from scripts.rd_gen_real_scenes import OUT  # noqa: E402
from src.rd_tasks import N_FRAMES, RDSplit, carrada_boxes, carrada_sequences  # noqa: E402

N_SAMPLES, N_VAL, L = 8016, 100, 8


def windows(split, n=None, size=50):
    meta = torch.load(RADSEQ / f"data/carrada_seq_n{size}" / f"{split}_labels.pt", weights_only=False)["meta"]
    return meta[:n]


def part(split, wins, repeat_to=None):
    real = RDSplit("carrada", split)
    index, start = {}, 0
    for seq, frames in carrada_sequences(split):
        index.update({(seq, f): start + j for j, f in enumerate(frames)})
        start += len(frames)
    assert start == len(real.rd)
    rd, sample_idx, keys, objs = [], [], [], []
    for w in wins:
        base = len(rd)
        rd += [real.rd[index[(w["recording"], f)]] for f in w["samples"]]
        for t in range(N_FRAMES - 1, L):
            sample_idx.append(base + t)
            keys.append(f"real/{w['recording']}/{w['samples'][t]}")
            b = carrada_boxes(w["recording"]).get(w["samples"][t])
            objs.append(np.zeros((0, 5), np.int64) if b is None else b)
    if repeat_to:
        k = [i % len(sample_idx) for i in range(repeat_to)]
        sample_idx, keys, objs = [sample_idx[i] for i in k], [keys[i] for i in k], [objs[i] for i in k]
    return np.stack(rd).astype(np.float32), sample_idx, keys, objs


def build(size=50):
    out = OUT[f"real_n{size}"]
    if (out / "info.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    tr = windows("train", size=size)
    assert len(tr) == size
    info = {"source": f"real_n{size}", "code_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(), "windows": [(w["recording"], w["samples"][0]) for w in tr],
            "recordings": len({w["recording"] for w in tr})}
    for split, (rd, sample_idx, keys, objs) in {"train": part("train", tr, N_SAMPLES),
                                                "val": part("val", windows("val", N_VAL, size))}.items():
        n_obj = np.array([len(o) for o in objs])
        flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, rd=rd, sample_idx=np.array(sample_idx), keys=np.array(keys), n_obj=n_obj, objs=flat)
        tmp.rename(out / f"{split}.npz")
        info.update({f"{split}_frames": len(rd), f"{split}_samples": len(sample_idx),
                     f"{split}_distinct_samples": len(set(sample_idx)), f"{split}_objects": int(n_obj.sum()),
                     f"{split}_objects_by_class": np.bincount(flat[:, 0], minlength=3).tolist()})
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "windows"}, indent=1))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    build(ap.parse_args().n)


if __name__ == "__main__":
    main()
