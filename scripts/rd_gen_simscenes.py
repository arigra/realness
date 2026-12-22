"""gen_simscenes_n<N> (docs/notes/rd_gen_simscenes_prereg.md): the data-size curve's DiT fine-tuned on N real sequences
(the same snapshot as gen_n<N>, results/rd_gencurve/realism_n<N>.json) draws maps for the COHERENT simulator's scenes
instead of the N real object lists. Scenes = the coherent set's own 1,002 training sequences of 12 frames (seeds
rd_synth.SEED0 + i, regenerated; their labels equal the coherent cache's), each cut into the 8-frame windows 0..7 and
4..11 = 2,004 windows; samples t = 4..7 of each window = exactly the coherent set's 8,016 samples and labels (boxes).
The DiT is conditioned on the box centres (as radSeq's real tracks: box centre, slot by object id, at most 8 objects);
it sees positions only, no class. Draw seeds, sampler (100 steps, eta 1, guidance 1) and input scale as
scripts/rd_gen_real_scenes.py. Monitoring val: window 0..7 of the coherent set's 100 val sequences.

    python scripts/rd_gen_simscenes.py scenes                         # coherent scene tracks -> data/rd_gen/coherent_scenes.npz
    python scripts/rd_gen_simscenes.py generate --source gen_simscenes_n50
    python scripts/rd_gen_simscenes.py train --source gen_simscenes_n50 --seed 1    # truth-test detector (synthetic only)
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
sys.path.insert(0, str(REPO))
import scripts.rd_gen_real_scenes as G  # noqa: E402
from src import rd_synth as S  # noqa: E402
from src.rd_tasks import N_FRAMES  # noqa: E402

CURVE_N = (50, 100)
SOURCES = tuple(f"gen_simscenes_n{n}" for n in CURVE_N)
OUT = {s: S.SIMS / f"current/carrada/dit_gen/{s}/rd_task" for s in SOURCES}
SCENES = REPO / "data/rd_gen/coherent_scenes.npz"
L, M, BATCH = 8, 8, 32
WINDOWS = {"train": (0, 4), "val": (0,)}


class RDCache(G.RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def build(source, force=False):
    assert (OUT[source] / "info.json").exists(), f"{OUT[source]} not generated yet"
    return OUT[source]


def scenes():
    """Rows [seq, frame, id, cls 0..2, r1, d1, r2, d2] of every labelled object, per split; checked against the cache."""
    out = {}
    for split, n_seq in (("train", S.N_TRAIN_SEQ), ("val", S.N_VAL_SEQ)):
        z = np.load(S.OUT["coherent"] / f"{split}.npz")
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        rows, t0 = [], time.time()
        for i in range(n_seq):
            lab = S.make_simulator("coherent", S.SEED0[split] + i).gen_sequence()["labels"]
            for t in range(S.SEQ_LEN):
                if t >= N_FRAMES - 1:
                    k = i * (S.SEQ_LEN - N_FRAMES + 1) + t - (N_FRAMES - 1)
                    assert np.array_equal(S._objects(lab[t]), z["objs"][bounds[k]:bounds[k + 1]]), (split, i, t)
                rows += [[i, t, int(o["id"]), int(o["cls"]) - 1, *o["box"]] for o in lab[t]]
            if i % 100 == 0:
                print(f"{split}: {i}/{n_seq} sequences, {time.time() - t0:.0f} s", flush=True)
        out[split] = np.array(rows, np.int64).reshape(-1, 8)
    SCENES.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SCENES, **out)
    print({k: v.shape for k, v in out.items()})


def windows(rows, split):
    """[(seq, w0)], traj (n, M, L, 2) box centres, present (n, M, L), labels[n][t] (k, 5) for t in 0..L-1."""
    items, traj, present, labels = [], [], [], []
    for i in range(S.N_TRAIN_SEQ if split == "train" else S.N_VAL_SEQ):     # sequences without objects included
        seq = rows[rows[:, 0] == i]
        for w0 in WINDOWS[split]:
            win = seq[(seq[:, 1] >= w0) & (seq[:, 1] < w0 + L)]
            ids = sorted(set(win[:, 2].tolist()))[:M]
            tr, pr = np.zeros((M, L, 2), np.float32), np.zeros((M, L), bool)
            for _, t, oid, _, r1, d1, r2, d2 in win:
                if oid in ids:
                    tr[ids.index(oid), t - w0] = ((r1 + r2) / 2, (d1 + d2) / 2)
                    pr[ids.index(oid), t - w0] = True
            items.append((i, w0))
            traj.append(tr)
            present.append(pr)
            labels.append([win[win[:, 1] == w0 + t][:, 3:8] for t in range(L)])
    return items, np.stack(traj), np.stack(present), labels


def generate(source, steps):
    n = int(source.removeprefix("gen_simscenes_n"))
    gen = G.spec(f"gen_n{n}")
    z = np.load(SCENES)
    plan = {s: windows(z[s], s) for s in ("train", "val")}
    assert len(plan["train"][0]) == 2 * S.N_TRAIN_SEQ, len(plan["train"][0])
    model, cfg, _, sample = G.load(f"gen_n{n}")         # pops realness's "src"; everything needed is imported above
    out = OUT[source]
    out.mkdir(parents=True, exist_ok=True)
    raw = {}
    for split, (items, traj, present, labels) in plan.items():
        rd, keys, sample_idx, objs = [], [], [], []
        t0 = time.time()
        for s in range(0, len(items), BATCH):
            sl = slice(s, s + BATCH)
            lab = {"traj": torch.from_numpy(traj[sl]), "present": torch.from_numpy(present[sl])}
            x = sample(model, cfg, lab, torch.device("cuda"), steps=steps, guidance=1.0, seed=1_000_003 + s,
                       eta=1.0).numpy()
            for (i, w0), seq_x, seq_lab in zip(items[sl], x, labels[sl]):
                base = len(rd) * L
                rd.append(seq_x.astype(np.float32))
                for t in range(N_FRAMES - 1, L):
                    sample_idx.append(base + t)
                    keys.append(f"{source}/{i:05d}/{w0 + t:02d}")
                    objs.append(seq_lab[t].astype(np.int64).reshape(-1, 5))
            print(f"{split}: {min(s + BATCH, len(items))}/{len(items)} windows, {time.time() - t0:.0f} s", flush=True)
        raw[split] = (np.concatenate(rd), sample_idx, keys, objs)
    mu_r, sd_r = S.real_input_stats()
    mu_s, sd_s = float(raw["train"][0].mean()), float(raw["train"][0].std())
    info = {"source": source, "code_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
            "generator": gen["ckpt"], "weights": gen["weights"], "sampler_steps": steps, "eta": 1.0, "guidance": 1.0,
            "scenes": "coherent simulator train sequences (rd_synth.SEED0 + i), windows 0..7 and 4..11",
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
    if True:                                            # train labels = the coherent set's, sample for sample
        c = np.load(S.OUT["coherent"] / "train.npz")
        t = np.load(out / "train.npz")
        assert np.array_equal(c["n_obj"], t["n_obj"]) and np.array_equal(c["objs"], t["objs"])
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def train(source, seed):
    import scripts.rd_truth_train as T
    T.OUT, T.RDCache, T.build, T.SOURCES = OUT, RDCache, build, SOURCES
    T.RUNS, T.RESULTS = REPO / "data/rd_gen/runs", REPO / "results/rd_gen"
    sys.argv = [sys.argv[0], "--source", source, "--seed", str(seed)]
    T.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("scenes", "generate", "train"))
    ap.add_argument("--source", choices=SOURCES)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.stage == "scenes":
        scenes()
    elif a.stage == "generate":
        generate(a.source, a.steps)
    else:
        train(a.source, a.seed)
