"""Arm e, physics-consistent transplant (docs/notes/rd_transplant_prereg.md): N's own real object tracks (5 frames,
true dB, radSeq data/carrada_seq_n<N>) moved to situations resampled from N's real labels, with range/Doppler shifts,
-40 log10(R1/R0) dB power change and the noise floor re-inserted, on the coherent simulator's scenes rendered without
objects. 8,016 train samples (each its own 5-frame stack), 800 monitoring val samples.

    python scripts/rd_transplant.py build --n 25          # backgrounds (if missing, GPU) + the set
    python scripts/rd_transplant.py check --n 25          # 12 transplanted samples next to 12 real ones -> PNG
    python scripts/rd_transplant.py train --n 25          # synthetic-only truth run (scripts/rd_truth_train.py)
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
RADSEQ = Path("/truenas/home/arigra/permuter/ariGranevich/radSeq")
sys.path.insert(0, str(REPO))
from src import rd_synth as S  # noqa: E402
from src.rd_step5 import HD, HR, ZERO, taper  # noqa: E402
from src.rd_tasks import N_FRAMES, carrada_boxes  # noqa: E402

R_M, V_MS, R, D = 0.195, 0.42, 256, 64
SIG_R, SIG_V, TRIES = 0.5, 0.2, 50
NEAR, VISIBLE_DB = 5, 3.0           # amendment: 5 nearest tracks by range; label kept if peak >= floor + 3 dB
N_VAL = 800
SOURCES = tuple(f"transplant_n{n}" for n in (25, 100))
OUT = {s: S.SIMS / f"current/carrada/transplant/{s}/rd_task" for s in SOURCES}
BG = REPO / "data/rd_transplant"


class RDCache(S.RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def build_check(source, force=False):
    assert (OUT[source] / "info.json").exists(), f"{OUT[source]} not built yet"
    return OUT[source]


def backgrounds(split, n_seq=None):
    """Coherent scenes (seeds SEED0 + i) rendered without objects, dB, (n_seq, 12, R, D); cached on disk."""
    n_seq = n_seq or (S.N_TRAIN_SEQ if split == "train" else S.N_VAL_SEQ)
    p = BG / f"coherent_empty_{split}.npy"
    if p.exists():
        return np.load(p, mmap_mode="r")[:n_seq]

    class Empty(S._coherent_cls()):
        def _objects(self):
            return []

    x = np.zeros((n_seq, S.SEQ_LEN, R, D), np.float32)
    for i in range(n_seq):
        g = torch.Generator().manual_seed(S.SEED0[split] + i)
        x[i] = Empty(seq_len=S.SEQ_LEN, generator=g, device=torch.device("cuda")).gen_sequence()["x"].float().cpu()
        if i % 100 == 0:
            print(f"background {split}: {i}/{n_seq}", flush=True)
    if n_seq == (S.N_TRAIN_SEQ if split == "train" else S.N_VAL_SEQ):
        BG.mkdir(parents=True, exist_ok=True)
        tmp = BG / f"coherent_empty_{split}.{os.getpid()}.npy"
        np.save(tmp, x)
        tmp.rename(p)
    return x


def real_n(n):
    """N's real windows: x (W, 8, R, D) dB and per window per frame the boxes [cls, r1, d1, r2, d2]."""
    d = RADSEQ / f"data/carrada_seq_n{n}"
    x = np.load(d / "train_x.npy", mmap_mode="r")
    meta = torch.load(d / "train_labels.pt", weights_only=False)["meta"]
    empty = np.zeros((0, 5), np.int64)
    boxes = [[np.asarray(carrada_boxes(m["recording"]).get(f, empty)).reshape(-1, 5) for f in m["samples"]]
             for m in meta]
    return x, boxes


def bank(x, boxes):
    """5-frame tracks: instances linked across frames by box overlap; per frame the window, peak, floor, box."""
    tracks, stats = [], {"tried": 0, "edge": 0, "other_box": 0}
    for w in range(len(boxes)):
        for s0 in range(len(boxes[w]) - N_FRAMES + 1):
            for b0 in boxes[w][s0]:
                chain, ok = [b0], True
                for k in range(1, N_FRAMES):            # same class, nearest centre within 6 cells
                    cand = [b for b in boxes[w][s0 + k] if b[0] == b0[0]]
                    if not cand:
                        ok = False
                        break
                    prev = chain[-1]
                    dist = [abs((b[1] + b[3]) - (prev[1] + prev[3])) / 2 + abs((b[2] + b[4]) - (prev[2] + prev[4])) / 2
                            for b in cand]
                    if min(dist) > 6:
                        ok = False
                        break
                    chain.append(cand[int(np.argmin(dist))])
                if not ok:
                    continue
                stats["tried"] += 1
                per = []
                for k, (c, r1, d1, r2, d2) in enumerate(chain):
                    f = x[w, s0 + k]
                    sub = f[r1:r2 + 1, d1:d2 + 1]
                    pi, pj = np.unravel_index(np.argmax(sub), sub.shape)
                    pr, pd = r1 + pi, d1 + pj
                    if pr - HR < 0 or pr + HR >= R:
                        stats["edge"] += 1
                        break
                    cols = set((np.arange(pd - HD, pd + HD + 1) % D).tolist())
                    if any(ob[1] <= pr + HR and ob[3] >= pr - HR and cols & set(range(ob[2], ob[4] + 1))
                           for ob in boxes[w][s0 + k] if not np.array_equal(ob, [c, r1, d1, r2, d2])):
                        stats["other_box"] += 1
                        break
                    patch = f[pr - HR:pr + HR + 1][:, np.arange(pd - HD, pd + HD + 1) % D]
                    per.append({"w": w, "f": s0 + k, "r": int(pr), "d": int(pd), "floor": float(np.median(patch)),
                                "box": (r1 - pr, d1 - pd, r2 - pr, d2 - pd), "rc": (r1 + r2) / 2})
                if len(per) == N_FRAMES:
                    last = chain[-1]
                    tracks.append({"cls": int(b0[0]), "frames": per, "rc": (last[1] + last[3]) / 2,
                                   "dc": (last[2] + last[4]) / 2})
    return tracks, stats


def situations(boxes):
    """N's real samples (t = 4..7 of each window): class lists, and per class (range m, speed m/s) of every object."""
    comps, rv = [], {c: [] for c in range(3)}
    for w in boxes:
        for t in range(N_FRAMES - 1, len(w)):
            comps.append([int(b[0]) for b in w[t]])
            for c, r1, d1, r2, d2 in w[t]:
                rv[int(c)].append(((r1 + r2) / 2 * R_M, ((d1 + d2) / 2 - ZERO) * V_MS))
    return comps, {c: np.array(v).reshape(-1, 2) for c, v in rv.items()}


def place(stack, tr, dr, dd, x_real, w_taper):
    """The moved track's 5 frames: [(rows, cols, new values)] (nothing written) and the visibility of its last frame:
    peak inside the moved box minus the local noise floor (median of the background window), dB."""
    out = []
    for k, q in enumerate(tr["frames"]):
        src = x_real[q["w"], q["f"]][q["r"] - HR:q["r"] + HR + 1][:, np.arange(q["d"] - HD, q["d"] + HD + 1) % D]
        rows = np.arange(q["r"] + dr - HR, q["r"] + dr + HR + 1)
        cols = np.arange(q["d"] + dd - HD, q["d"] + dd + HD + 1) % D
        wk = w_taper.copy()
        scol = np.arange(q["d"] - HD, q["d"] + HD + 1) % D
        static = np.minimum(np.abs(scol - ZERO), D - np.abs(scol - ZERO)) <= 1
        wk[:, static & (np.abs(np.arange(-HD, HD + 1)) >= 2)] = 0.0
        r0k, r1k = max(q["rc"], 0.5) * R_M, max(q["rc"] + dr, 0.5) * R_M
        gain = 10 ** (-40 * np.log10(r1k / r0k) / 10)
        s = np.maximum(10 ** ((src - q["floor"]) / 10) - 1, 0)
        bg = stack[k][np.ix_(rows, cols)]
        floor_bg = float(np.median(bg))
        new = 10 * np.log10(10 ** (bg / 10) + wk * s * gain * 10 ** (floor_bg / 10))
        out.append((rows, cols, new))
    br1, bd1, br2, bd2 = q["box"]                       # last frame: box relative to the peak, centred in the window
    win = new[max(HR + br1, 0):min(HR + br2, 2 * HR) + 1, max(HD + bd1, 0):min(HD + bd2, 2 * HD) + 1]   # box in window
    vis = float(win.max() - floor_bg)
    return out, vis


def compose(n_samples, bg, tracks, comps, rv, x_real, seed):
    """n_samples 5-frame stacks (dB) on backgrounds bg (n_seq, 12, R, D) and their labels at the last frame."""
    rng = np.random.default_rng(seed)
    w_taper = taper()
    by_cls = {c: [t for t in tracks if t["cls"] == c] for c in range(3)}
    rc_all = {c: np.array([t["rc"] for t in by_cls[c]]) for c in range(3)}
    vlim = {c: (rv[c][:, 1].min(), rv[c][:, 1].max()) if len(rv[c]) else (0, 0) for c in range(3)}
    rd = np.zeros((n_samples * N_FRAMES, R, D), np.float32)
    objs, stats = [], {"placed": 0, "skipped": 0, "dropped_invisible": 0}
    for i in range(n_samples):
        seq, t = divmod(i, S.SEQ_LEN - N_FRAMES + 1)
        t += N_FRAMES - 1
        stack = np.array(bg[seq % len(bg), t - N_FRAMES + 1:t + 1], np.float32)
        labels, taken = [], []
        for c in comps[rng.integers(len(comps))]:
            if not by_cls[c] or not len(rv[c]):
                stats["skipped"] += 1
                continue
            for _ in range(TRIES):
                r_m, v = rv[c][rng.integers(len(rv[c]))]
                r_m, v = r_m + rng.normal(0, SIG_R), float(np.clip(v + rng.normal(0, SIG_V), *vlim[c]))
                near = np.argsort(np.abs(rc_all[c] - r_m / R_M), kind="stable")[:NEAR]
                tr = by_cls[c][int(rng.choice(near))]
                dr = int(round(r_m / R_M - tr["rc"]))
                dd = int(round(v / V_MS + ZERO - tr["dc"]))
                rows_ok = all(0 <= q["r"] + dr - HR and q["r"] + dr + HR < R for q in tr["frames"])
                ql = tr["frames"][-1]
                br1, bd1, br2, bd2 = ql["box"]
                box = (ql["r"] + dr + br1, ql["d"] + dd + bd1, ql["r"] + dr + br2, ql["d"] + dd + bd2)
                if not rows_ok or box[1] < 0 or box[3] >= D:
                    continue
                win = (ql["r"] + dr - HR, ql["r"] + dr + HR, ql["d"] + dd - HD, ql["d"] + dd + HD)
                if any(a[0] <= win[1] and win[0] <= a[1] and a[2] <= win[3] and win[2] <= a[3] for a in taken):
                    continue
                frames, vis = place(stack, tr, dr, dd % D, x_real, w_taper)
                if vis < VISIBLE_DB:                    # CARRADA-style visibility: drop the label and the paste
                    stats["dropped_invisible"] += 1
                    break
                for k, (rows, cols, new) in enumerate(frames):
                    stack[k][np.ix_(rows, cols)] = new
                taken.append(win)
                labels.append([c, *box])
                stats["placed"] += 1
                break
            else:
                stats["skipped"] += 1
        rd[i * N_FRAMES:(i + 1) * N_FRAMES] = stack
        objs.append(np.array(labels, np.int64).reshape(-1, 5))
        if i % 1000 == 0:
            print(f"compose: {i}/{n_samples}", flush=True)
    return rd, objs, stats


def build(n):
    source = f"transplant_n{n}"
    x_real, boxes = real_n(n)
    tracks, bstats = bank(x_real, boxes)
    comps, rv = situations(boxes)
    print(f"N={n}: bank {len(tracks)} tracks by class {np.bincount([t['cls'] for t in tracks], minlength=3).tolist()}, "
          f"{bstats}", flush=True)
    parts = {}
    for split, n_s, seed in (("train", S.N_TRAIN_SEQ * (S.SEQ_LEN - N_FRAMES + 1), 7000 + n), ("val", N_VAL, 8000 + n)):
        rd, objs, st = compose(n_s, backgrounds(split), tracks, comps, rv, x_real, seed)
        parts[split] = (rd, objs, st)
        print(split, st, flush=True)
    mu_r, sd_r = S.real_input_stats()
    mu_s, sd_s = float(parts["train"][0].mean()), float(parts["train"][0].std())
    out = OUT[source]
    out.mkdir(parents=True, exist_ok=True)
    info = {"source": source, "code_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(), "bank_tracks": len(tracks),
            "bank_by_class": np.bincount([t["cls"] for t in tracks], minlength=3).tolist(), "bank_stats": bstats,
            "source_train_mean": mu_s, "source_train_std": sd_s, "real_train_input_mean": mu_r,
            "real_train_input_std": sd_r}
    for split, (rd, objs, st) in parts.items():
        rd = (rd - mu_s) / sd_s * sd_r + mu_r
        n_obj = np.array([len(o) for o in objs])
        flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
        sample_idx = np.arange(len(objs)) * N_FRAMES + N_FRAMES - 1
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, rd=rd.astype(np.float32), sample_idx=sample_idx, keys=np.array([f"{source}/{i:05d}" for i in
                                                                                         range(len(objs))]),
                 n_obj=n_obj, objs=flat)
        tmp.rename(out / f"{split}.npz")
        info.update({f"{split}_samples": len(objs), f"{split}_objects": int(n_obj.sum()), f"{split}_compose": st,
                     f"{split}_objects_by_class": np.bincount(flat[:, 0], minlength=3).tolist()})
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def check(n, n_bg=4):
    """12 transplanted samples (frame t) next to 12 real samples of N, dB, boxes in white -> PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x_real, boxes = real_n(n)
    tracks, _ = bank(x_real, boxes)
    comps, rv = situations(boxes)
    comps = [c for c in comps if c]                     # show samples with objects
    rd, objs, _ = compose(12, backgrounds("train", n_bg), tracks, comps, rv, x_real, 123)
    real = [(w, t) for w in range(len(boxes)) for t in range(N_FRAMES - 1, 8) if len(boxes[w][t])][::3][:12]
    fig, ax = plt.subplots(4, 6, figsize=(18, 16), layout="constrained")
    for k in range(12):
        a = ax[2 * (k // 6), k % 6]
        m = rd[k * N_FRAMES + N_FRAMES - 1]
        a.imshow(m, origin="lower", aspect="auto", vmin=np.percentile(m, 5), vmax=np.percentile(m, 99.8))
        for c, r1, d1, r2, d2 in objs[k]:
            a.add_patch(plt.Rectangle((d1 - .5, r1 - .5), d2 - d1 + 1, r2 - r1 + 1, fill=False, ec="w"))
            a.text(d2 + 1, r2, ("ped", "cyc", "car")[c], color="w", fontsize=8, clip_on=True)
        a.set_title(f"transplant N={n} #{k}", fontsize=9)
        w, t = real[k]
        b = ax[2 * (k // 6) + 1, k % 6]
        m = np.asarray(x_real[w, t])
        b.imshow(m, origin="lower", aspect="auto", vmin=np.percentile(m, 5), vmax=np.percentile(m, 99.8))
        for c, r1, d1, r2, d2 in boxes[w][t]:
            b.add_patch(plt.Rectangle((d1 - .5, r1 - .5), d2 - d1 + 1, r2 - r1 + 1, fill=False, ec="w"))
            b.text(d2 + 1, r2, ("ped", "cyc", "car")[c], color="w", fontsize=8, clip_on=True)
        b.set_title(f"real N={n} window {w} t={t}", fontsize=9)
    fig.suptitle(f"transplant_n{n} (rows 1, 3) vs real N={n} samples (rows 2, 4), last frame, dB, own colour scale")
    p = REPO / f"results/rd_transplant/check_n{n}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=60)
    print(p)


def train(n, seed=1):
    import scripts.rd_truth_train as T
    T.OUT, T.RDCache, T.build, T.SOURCES = OUT, RDCache, build_check, SOURCES
    T.RUNS, T.RESULTS = REPO / "data/rd_gen/runs", REPO / "results/rd_gen"
    sys.argv = [sys.argv[0], "--source", f"transplant_n{n}", "--seed", str(seed)]
    T.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("build", "check", "train"))
    ap.add_argument("--n", type=int, required=True, choices=(25, 100))
    a = ap.parse_args()
    {"build": build, "check": check, "train": train}[a.stage](a.n)
