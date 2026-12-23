"""Arm f, transplant WITHOUT physics (docs/notes/rd_transplant_nophys_prereg.md): scripts/rd_transplant.py exactly
(same bank, situations, 5-nearest track choice, positions, visibility rule, backgrounds, seeds), except that a track
is pasted as rd_step5 pastes: no -40 log10(R1/R0) power shift and no linear noise-floor re-insertion, just
x' = (1 - w) bg + w (x_real - floor_real + floor_bg) in dB at the moved position. scripts/rd_transplant.py is imported,
not changed.

    python scripts/rd_transplant_nophys.py build --n 25
    python scripts/rd_transplant_nophys.py train --n 25
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_transplant as TP  # noqa: E402
from src.rd_step5 import HD, HR, ZERO  # noqa: E402

SOURCES = tuple(f"transplant_nophys_n{n}" for n in (25, 100))
OUT = {s: TP.S.SIMS / f"current/carrada/transplant/{s}/rd_task" for s in SOURCES}


def place(stack, tr, dr, dd, x_real, w_taper):
    """As TP.place (nothing written; same visibility measure), but a plain floor-matched paste with no power shift."""
    out = []
    for k, q in enumerate(tr["frames"]):
        src = x_real[q["w"], q["f"]][q["r"] - HR:q["r"] + HR + 1][:, np.arange(q["d"] - HD, q["d"] + HD + 1) % TP.D]
        rows = np.arange(q["r"] + dr - HR, q["r"] + dr + HR + 1)
        cols = np.arange(q["d"] + dd - HD, q["d"] + dd + HD + 1) % TP.D
        wk = w_taper.copy()
        scol = np.arange(q["d"] - HD, q["d"] + HD + 1) % TP.D
        static = np.minimum(np.abs(scol - ZERO), TP.D - np.abs(scol - ZERO)) <= 1
        wk[:, static & (np.abs(np.arange(-HD, HD + 1)) >= 2)] = 0.0
        bg = stack[k][np.ix_(rows, cols)]
        floor_bg = float(np.median(bg))
        new = (1 - wk) * bg + wk * (src - q["floor"] + floor_bg)
        out.append((rows, cols, new))
    br1, bd1, br2, bd2 = q["box"]
    win = new[max(HR + br1, 0):min(HR + br2, 2 * HR) + 1, max(HD + bd1, 0):min(HD + bd2, 2 * HD) + 1]
    return out, float(win.max() - floor_bg)


def build(n):
    TP.place = place
    source = f"transplant_nophys_n{n}"
    x_real, boxes = TP.real_n(n)
    tracks, bstats = TP.bank(x_real, boxes)
    comps, rv = TP.situations(boxes)
    parts = {}
    for split, n_s, seed in (("train", TP.S.N_TRAIN_SEQ * (TP.S.SEQ_LEN - TP.N_FRAMES + 1), 7000 + n),
                             ("val", TP.N_VAL, 8000 + n)):            # the same seeds as transplant_n<N>
        parts[split] = TP.compose(n_s, TP.backgrounds(split), tracks, comps, rv, x_real, seed)
        print(split, parts[split][2], flush=True)
    mu_r, sd_r = TP.S.real_input_stats()
    mu_s, sd_s = float(parts["train"][0].mean()), float(parts["train"][0].std())
    out = OUT[source]
    out.mkdir(parents=True, exist_ok=True)
    info = {"source": source, "code_md5": hashlib.md5(Path(__file__).read_bytes() + Path(TP.__file__).read_bytes())
            .hexdigest(), "bank_tracks": len(tracks), "bank_stats": bstats, "source_train_mean": mu_s,
            "source_train_std": sd_s, "real_train_input_mean": mu_r, "real_train_input_std": sd_r}
    for split, (rd, objs, st) in parts.items():
        rd = (rd - mu_s) / sd_s * sd_r + mu_r
        n_obj = np.array([len(o) for o in objs])
        flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, rd=rd.astype(np.float32), sample_idx=np.arange(len(objs)) * TP.N_FRAMES + TP.N_FRAMES - 1,
                 keys=np.array([f"{source}/{i:05d}" for i in range(len(objs))]), n_obj=n_obj, objs=flat)
        tmp.rename(out / f"{split}.npz")
        info.update({f"{split}_samples": len(objs), f"{split}_objects": int(n_obj.sum()), f"{split}_compose": st})
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


class RDCache(TP.RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def train(n, seed=1):
    import scripts.rd_truth_train as T
    T.OUT, T.RDCache, T.SOURCES = OUT, RDCache, SOURCES
    T.build = lambda s, force=False: (OUT[s] / "info.json").exists() and OUT[s] or sys.exit(f"{OUT[s]} not built")
    T.RUNS, T.RESULTS = REPO / "data/rd_gen/runs", REPO / "results/rd_gen"
    sys.argv = [sys.argv[0], "--source", f"transplant_nophys_n{n}", "--seed", str(seed)]
    T.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("build", "train"))
    ap.add_argument("--n", type=int, required=True, choices=(25, 100))
    a = ap.parse_args()
    {"build": build, "train": train}[a.stage](a.n)
