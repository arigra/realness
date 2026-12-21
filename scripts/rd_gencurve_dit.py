"""Data-size curve, generator side (docs/notes/rd_gencurve_prereg.md): fine-tune radSeq's simulator-pretrained CARRADA
DiT (patch 16, checkpoints/carrada_pre_p16/epoch_0040.pt raw: the snapshot carrada_ft_p16 came from) on only N real
train sequences, with radSeq's October n50 recipe, then choose the snapshot by realism on val half A and gate it on
half B with radSeq's own sweep. N = 50 is radSeq's October model itself (same recipe, same subset), reused.

Subsets: radSeq scripts/make_radial_subset.py, data/carrada_seq_n<N> = the first N of one fixed permutation (seed 0)
of the 1,005 train sequences, so 25 < 50 < 100 < 250 are nested; val/test are links to the full cache.
Recipe: configs/carrada_ft_p16.yaml with the subset cache, 384 epochs, a snapshot (and val) every 32 epochs, as
run_carrada_detector.sh trained n50; never more optimiser steps than radSeq's full-data fine-tune (77 epochs x 125 =
9,625): N = 250 gets 300 epochs, a snapshot every 25 (12 snapshots, 9,300 steps).
Sweep: radSeq scripts/realism_sweep.py with run_carrada_detector.sh's arguments (n 32, 250 steps, eta 1, raw and EMA,
peak 5.0 dB, spread val halves), reference = the pretrained snapshot.
-> data/rd_gencurve/dit/n<N>/ (config, snapshots, log), results/rd_gencurve/realism_n<N>.json

    python scripts/rd_gencurve_dit.py --n 250
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
RADSEQ = Path("/truenas/home/arigra/permuter/ariGranevich/radSeq")
PRE = "checkpoints/carrada_pre_p16/epoch_0040.pt"
FULL_STEPS, BATCH = 9_625, 8


def recipe(n):
    spe = n // BATCH                                     # drop_last, as radSeq's loader
    epochs, every = 384, 32
    if epochs * spe > FULL_STEPS:
        every = FULL_STEPS // spe // 12
        epochs = 12 * every
    return epochs, every


def run(cmd, log):
    env = dict(os.environ, PYTHONPATH=".", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with open(log, "a") as f:
        subprocess.run(cmd, cwd=RADSEQ, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test only")
    a = ap.parse_args()
    n, py = a.n, sys.executable
    out = REPO / "results/rd_gencurve"
    out.mkdir(parents=True, exist_ok=True)
    sel = out / f"realism_n{n}.json"
    if n == 50:                                          # radSeq's October model: same recipe and subset
        shutil.copy(RADSEQ / "samples/carrada_realrealism_n50.json", sel)
        print("n50: reused radSeq's October fine-tune and sweep", json.loads(sel.read_text())["chosen"]["key"])
        return
    d = REPO / f"data/rd_gencurve/dit/n{n}"
    d.mkdir(parents=True, exist_ok=True)
    log = d / "pipeline.log"
    cache = f"data/carrada_seq_n{n}"
    if not (RADSEQ / cache / "DONE").exists():
        run([py, "scripts/make_radial_subset.py", "--n", str(n), "--full", "data/carrada_seq"], log)
    epochs, every = recipe(n)
    cfg = yaml.safe_load((RADSEQ / "configs/carrada_ft_p16.yaml").read_text())
    cfg["data"]["cache_dir"] = cache
    cfg["train"].update(epochs=epochs, snapshot_every_epochs=every, val_every_epochs=every, init_from=PRE,
                        init_weights="raw", ckpt_dir=str(d / "ckpt"), log_file=str(d / "train.log"))
    (d / "config.yaml").write_text(f"# realness data-size curve: patch 16, fine-tuned on {cache} from {PRE} (raw)\n"
                                   + yaml.safe_dump(cfg, sort_keys=False))
    ck = d / "ckpt"
    if a.max_steps:
        run([py, "-c", "import sys, yaml; from src.train import train; "
             f"train(yaml.safe_load(open('{d / 'config.yaml'}')), max_steps={a.max_steps})"], log)
        return
    if not (ck / "STAGE_DONE").exists():
        args = [py, "-m", "src.train", "--config", str(d / "config.yaml")]
        if (ck / "last.pt").exists():
            args += ["--resume", str(ck / "last.pt")]
        run(args, log)
        (ck / "STAGE_DONE").touch()
    if '"chosen"' not in (sel.read_text() if sel.exists() else ""):
        c = []
        for ep in range(every, epochs + 1, every):
            c += ["--ckpt", f"n{n}_ep{ep}={ck / f'epoch_{ep:04d}.pt'}"]
        run([py, "scripts/realism_sweep.py", *c, "--reference", f"p16_pre={PRE}", "--cache", cache, "--n", "32",
             "--spread", "--ddma-slot", "0", "--peak-db", "5.0", "--out", str(sel)], log)
    print(f"n{n}:", json.loads(sel.read_text())["chosen"])


if __name__ == "__main__":
    main()
