"""gen_real_scenes (docs/notes/rd_gen_real_scenes_prereg.md): radSeq's fine-tuned CARRADA DiT (carrada_ft_p16, the
snapshot its realism study chose: epoch 32, EMA weights) draws maps for the REAL CARRADA train object lists (radSeq's
data/carrada_seq train split: 8-frame sequences with each object's range/Doppler track; the DiT sees positions only,
no class). No generator is trained. Labels = CARRADA's own boxes of those frames (range_doppler_light.json).

Format and scale as every realness synthetic set (src/rd_synth.py): 5-frame samples t = 4..7 of each 8-frame sequence;
the 1,002 first label lists drawn twice (seeds differ) = 2,004 sequences = 8,016 samples; maps standardised by their
own mean/std, then mapped to the real training input's mean/std. Monitoring val: 100 sequences from radSeq's real val
label lists (the detector's real val is scored separately, as always).

    python scripts/rd_gen_real_scenes.py --steps 100            # writes the set (GPU of this session)
    python scripts/rd_gen_real_scenes.py --check                # 4 sequences at 250 / 100 / 50 steps vs real -> PNG

gen_n50 (docs/notes/rd_gen_n50_prereg.md): the same, with radSeq's DiT fine-tuned on only 50 real train sequences
(carrada_ft50_p16, epoch 32, raw weights: the snapshot its realism study chose), drawing those 50 sequences' own object
lists (radSeq data/carrada_seq_n50), each ~40 times (2,004 draws).
    python scripts/rd_gen_real_scenes.py --source gen_n50 --steps 100
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
RADSEQ = Path("/truenas/home/arigra/permuter/ariGranevich/radSeq")
sys.path.insert(0, str(REPO))
from src.rd_synth import SIMS, RDCache as _RDCache, real_input_stats  # noqa: E402
from src.rd_tasks import N_FRAMES, carrada_boxes  # noqa: E402

GEN = {"gen_real_scenes": {"ckpt": "checkpoints/carrada_ft_p16/epoch_0032.pt", "weights": "ema", "cache": "data/carrada_seq",
                           "lists": 1002},
       "gen_n50": {"ckpt": "checkpoints/carrada_ft50_p16/epoch_0032.pt", "weights": "raw", "cache": "data/carrada_seq_n50",
                   "lists": 50}}
SOURCE = "gen_real_scenes"
CURVE_N = (25, 50, 100, 250)                         # docs/notes/rd_gencurve_prereg.md
OUT = {s: SIMS / f"current/carrada/dit_gen/{s}/rd_task"
       for s in (*GEN, *(f"{k}_n{n}" for k in ("gen", "real") for n in CURVE_N))}


def spec(source):
    """gen_n<N> of the data-size curve: the DiT fine-tuned on N sequences, snapshot chosen by radSeq's realism sweep
    (results/rd_gencurve/realism_n<N>.json), drawing those N sequences' object lists."""
    if source in GEN:
        return GEN[source]
    n = int(source.removeprefix("gen_n"))
    c = json.loads((REPO / f"results/rd_gencurve/realism_n{n}.json").read_text())["chosen"]
    return {"ckpt": c["ckpt"], "weights": c["weights"], "cache": f"data/carrada_seq_n{n}", "lists": n}
N_SEQ, N_VAL, BATCH, L = 2004, 100, 32, 8


class RDCache(_RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def build(source, force=False):
    """The set is generated in the session (this script); a training job only checks that it exists."""
    assert (OUT[source] / "info.json").exists(), f"{OUT[source]} not generated yet"
    return OUT[source]


def load(source):
    # both repos name their package "src": realness's modules are imported above; hand the name to radSeq's
    sys.modules.pop("src")
    sys.path.insert(0, str(RADSEQ))
    import os
    os.chdir(RADSEQ)                                    # radSeq resolves its cache paths relative to its repo
    from src.sample import load_trajectory_conditioned, sample_trajectory_conditioned
    from src.scene_data import SceneSequenceDataset
    g = spec(source)
    model, cfg = load_trajectory_conditioned(str(RADSEQ / g["ckpt"]), torch.device("cuda"), weights=g["weights"])
    data = {s: SceneSequenceDataset(RADSEQ / g["cache"], s, normalise=False) for s in ("train", "val")}
    return model, cfg, data, sample_trajectory_conditioned


def draw(model, cfg, ds, idx, steps, seed, sample):
    lab = {"traj": ds.traj[idx], "present": ds.present[idx]}
    return sample(model, cfg, lab, torch.device("cuda"), steps=steps, guidance=1.0, seed=seed, eta=1.0).numpy()


def boxes(meta, t):
    b = carrada_boxes(meta["recording"]).get(meta["samples"][t])
    return np.zeros((0, 5), np.int64) if b is None else b


def check(source, model, cfg, data, sample):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = data["train"]
    idx = [i for i in range(len(ds.meta)) if len(boxes(ds.meta[i], 6))][::7][:4]
    rows = {"real (radSeq dB)": np.stack([np.asarray(ds.x[i][6], np.float32) for i in idx])}
    for steps in (250, 100, 50):
        t = time.time()
        rows[f"DiT, {steps} steps"] = draw(model, cfg, ds, idx, steps, 7, sample)[:, 6]
        print(steps, "steps", round(time.time() - t, 1), "s", flush=True)
    fig, ax = plt.subplots(len(rows), 4, figsize=(11, 4 * len(rows)), layout="constrained")
    for a, (name, m) in zip(ax, rows.items()):
        for q, x, i in zip(a, m, idx):
            im = q.imshow(x, origin="lower", aspect="auto", vmin=36, vmax=60)
            for c, r1, d1, r2, d2 in boxes(ds.meta[i], 6):
                q.add_patch(plt.Rectangle((d1 - .5, r1 - .5), d2 - d1 + 1, r2 - r1 + 1, fill=False, ec="w"))
                q.text(d2 + 1, r2, ("ped", "cyc", "car")[c], color="w", fontsize=8, clip_on=True)
            q.set_title(f"{name}\n{ds.meta[i]['recording']} {ds.meta[i]['samples'][6]}", fontsize=8)
    fig.colorbar(im, ax=ax, label="dB", shrink=0.4)
    out = REPO / ("results/rd_gen/check_steps.png" if source == SOURCE else f"results/rd_gen/check_steps_{source}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=70)
    stats = {k: {"median": float(np.median(v)), "p99": float(np.percentile(v, 99)), "max": float(v.max())}
             for k, v in rows.items()}
    print(json.dumps(stats, indent=1))


def generate(source, model, cfg, data, sample, steps):
    out, n = OUT[source], spec(source)["lists"]
    out.mkdir(parents=True, exist_ok=True)
    plan = {"train": [(r, i) for r in range(-(-N_SEQ // n)) for i in range(n)][:N_SEQ],
            "val": [(0, i) for i in range(min(N_VAL, len(data["val"].meta)))]}
    raw = {}
    for split, items in plan.items():
        ds, rd, keys, sample_idx, objs = data[split], [], [], [], []
        t0 = time.time()
        for s in range(0, len(items), BATCH):
            chunk = items[s:s + BATCH]
            x = draw(model, cfg, ds, [i for _, i in chunk], steps, 1_000_003 * (chunk[0][0] + 1) + chunk[0][1], sample)
            for (r, i), seq in zip(chunk, x):
                base = len(rd) * L
                rd.append(seq.astype(np.float32))
                for t in range(N_FRAMES - 1, L):
                    sample_idx.append(base + t)
                    keys.append(f"{source}/{r}/{ds.meta[i]['recording']}/{ds.meta[i]['samples'][t]}")
                    objs.append(boxes(ds.meta[i], t))
            print(f"{split}: {min(s + BATCH, len(items))}/{len(items)} sequences, {time.time() - t0:.0f} s", flush=True)
        raw[split] = (np.concatenate(rd), sample_idx, keys, objs)
    mu_r, sd_r = real_input_stats()
    mu_s, sd_s = float(raw["train"][0].mean()), float(raw["train"][0].std())
    g = spec(source)
    info = {"source": source, "code_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(), "generator": g["ckpt"], "weights": g["weights"], "sampler_steps": steps, "eta": 1.0,
            "guidance": 1.0, "label_lists": f"radSeq {g['cache']} (train, {n} lists; val for monitoring)",
            "source_train_mean": mu_s, "source_train_std": sd_s, "real_train_input_mean": mu_r,
            "real_train_input_std": sd_r}
    for split, (rd, sample_idx, keys, objs) in raw.items():
        rd = (rd - mu_s) / sd_s * sd_r + mu_r
        n_obj = np.array([len(o) for o in objs])
        flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, rd=rd.astype(np.float32), sample_idx=np.array(sample_idx), keys=np.array(keys),
                 n_obj=n_obj, objs=flat)
        tmp.rename(out / f"{split}.npz")
        info.update({f"{split}_samples": len(sample_idx), f"{split}_objects": int(n_obj.sum()),
                     f"{split}_objects_by_class": np.bincount(flat[:, 0], minlength=3).tolist()})
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--source", default=SOURCE, choices=tuple(s for s in OUT if not s.startswith("real")))
    a = ap.parse_args()
    m, c, d, smp = load(a.source)
    check(a.source, m, c, d, smp) if a.check else generate(a.source, m, c, d, smp, a.steps)
