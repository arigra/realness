"""Data-size curve, detector side (docs/notes/rd_gencurve_prereg.md): the truth-test detector trained on N real
sequences (real_n<N>, scripts/rd_real_n50.py), for FT_STEPS steps, from one of three starts:
  a  random init (real-N only)
  b  the coherent-simulator truth-test detector (data/rd_truth/runs/coherent_unet_lr0.001_e200_s1/final.pt, shared)
  c  the truth-test detector trained on this N's generated set (data/rd_gen/runs/gen_n<N>_unet_lr0.001_e200_s1/final.pt)
  d  the truth-test detector trained on this N's DiT drawing the coherent simulator's scenes (gen_simscenes_n<N>,
     scripts/rd_gen_simscenes.py; docs/notes/rd_gen_simscenes_prereg.md)
  e  the truth-test detector trained on N's physics-consistent transplant set (transplant_n<N>, scripts/rd_transplant.py;
     docs/notes/rd_transplant_prereg.md)
  f  the same with transplant_nophys_n<N> (no power shift, plain paste; docs/notes/rd_transplant_nophys_prereg.md)
Everything else is scripts/rd_truth_train.py's main() as is (recipe from the gate: lr 1e-3, cosine, 5% warmup, batch
32, Doppler flip), only its length is FT_STEPS (20 epochs of the 8,016-sample repeated set = 5,000 steps) for all
arms. Real val at every 10% (500 steps); the final checkpoint is the result. Never loads test.

    python scripts/rd_gencurve_ft.py --n 50 --arm c
"""
import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_gen_real_scenes as G  # noqa: E402
import scripts.rd_real_n50 as RN  # noqa: E402
import scripts.rd_truth_train as T  # noqa: E402

FT_EPOCHS = 20                                          # x 250 steps = 5,000 steps
INIT = {"a": None, "b": REPO / "data/rd_truth/runs/coherent_unet_lr0.001_e200_s1/final.pt",
        "c": REPO / "data/rd_gen/runs/gen_n{n}_unet_lr0.001_e200_s1/final.pt",
        "d": REPO / "data/rd_gen/runs/gen_simscenes_n{n}_unet_lr0.001_e200_s1/final.pt",
        "e": REPO / "data/rd_gen/runs/transplant_n{n}_unet_lr0.001_e200_s1/final.pt",
        "f": REPO / "data/rd_gen/runs/transplant_nophys_n{n}_unet_lr0.001_e200_s1/final.pt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--arm", choices=tuple(INIT), required=True)
    ap.add_argument("--max-steps", type=int, default=0)
    a = ap.parse_args()
    source = f"ft_{a.arm}_n{a.n}"
    init = INIT[a.arm] and Path(str(INIT[a.arm]).format(n=a.n))
    if init is not None:
        assert init.exists(), f"pretrained detector missing: {init}"
    T.OUT = {source: G.OUT[f"real_n{a.n}"]}
    T.SOURCES = (source,)
    T.RDCache = lambda s, split: G.RDCache(f"real_n{a.n}", split)
    T.build = lambda s: RN.build(a.n)
    rec = T.recipe
    T.recipe = lambda: (*rec()[:2], FT_EPOCHS)
    T.RUNS, T.RESULTS = REPO / "data/rd_gencurve/runs", REPO / "results/rd_gencurve"
    base = T.CenterNetRD

    def model(*args):
        m = base(*args)
        if init is not None:
            m.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
            print(f"initialised from {init}", flush=True)
        return m

    T.CenterNetRD = model
    sys.argv = [sys.argv[0], "--source", source, "--seed", "1"] + (["--max-steps", str(a.max_steps)] if a.max_steps else [])
    T.main()


if __name__ == "__main__":
    main()
