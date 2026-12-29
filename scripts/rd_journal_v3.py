"""Queue v3 (docs/notes/second_detector_reduced_prereg.md): the reduced second-detector plan. NEW file; the training
code is scripts/rd_journal.py's det2 code and scripts/rd_truth_train.py, unchanged. Real val only, never test.

    python scripts/rd_journal_v3.py list
    python scripts/rd_journal_v3.py task det2grid <lr> <epochs>          # recipe grid on real data, seed 0
    python scripts/rd_journal_v3.py task det2real <seed>                 # chosen recipe on real data
    python scripts/rd_journal_v3.py task det2 <family> <source> <seed>   # synthetic only, after the gate
    python scripts/rd_journal_v3.py task det2ft <a|b|c|a55k> <draw> <seed> # N = 25: a real only, b coherent / c gen_n25 then real
    python scripts/rd_journal_v3.py task det2speed                       # seconds per step, no score kept
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
N = 25
SOURCES = (("synth", "coherent"), ("synth", "tuned"), ("engine2", "eng_obj_ped"), ("step7", "real_scene_simobj"),
           ("gen", "gen_n25"))
PRE = {"b": "coherent", "c": "gen_n25"}
SEEDS = (1, 2, 3, 4, 5)


def queue():
    q = [("det2grid", lr, ep) for lr, ep in (("0.001", 200), ("0.0003", 200), ("0.001", 100), ("0.0003", 100))]
    q += [("det2real", k) for k in SEEDS]
    q += [("det2", f, s, k) for f, s in SOURCES for k in SEEDS]
    q += [("det2ft", arm, d, k) for d in (0, 1, 2) for k in SEEDS for arm in ("a", "b")]
    q += [("det2ft", arm, 0, k) for k in SEEDS for arm in ("c", "a55k")]
    return q


def det2ft(arm, draw, seed):
    """scripts/rd_journal.ft2's fine-tune with the second detector, into data/rd_det2 and results/rd_det2."""
    import scripts.rd_gen_real_scenes as G
    import scripts.rd_gencurve_ft as F
    import scripts.rd_journal as J
    import scripts.rd_truth_train as T
    import torch
    if J.det2_gate() != "PASS":
        print("second detector FAILED its val gate: no low-data run")
        return
    sel = J.det2_recipe()
    lr, ep = float(sel["lr"]), int(sel["epochs"])
    real_set = J.subset_draw(N, draw) if draw else f"real_n{N}"
    assert (G.OUT[real_set] / "info.json").exists(), f"{real_set} is not built"
    init = J.DET2_RUNS / f"{PRE[arm]}_{J.DET2}_lr{lr:g}_e{ep}_s{seed}" / "final.pt" if arm in PRE else None
    if init is not None:
        assert init.exists(), f"pretrained detector missing: {init}"
    source = f"ft_{arm}_n{N}" + (f"_d{draw}" if draw else "")
    T.OUT, T.SOURCES = {source: G.OUT[real_set]}, (source,)
    T.RDCache = lambda s, split: G.RDCache(real_set, split)
    T.build = lambda s: G.OUT[real_set]
    T.recipe = lambda: (J.DET2, lr, J.A55K_EPOCHS if arm == "a55k" else F.FT_EPOCHS)
    T.RUNS, T.RESULTS = J.DET2_RUNS, J.DET2_RES
    base = T.CenterNetRD

    def model(*args):
        m = base(*args)
        if init is not None:
            m.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
            print(f"initialised from {init}", flush=True)
        return m

    T.CenterNetRD = model
    sys.argv = [sys.argv[0], "--source", source, "--seed", str(seed)]
    T.main()


def task(kind, *a):
    if kind == "det2ft":
        return det2ft(a[0], int(a[1]), int(a[2]))
    import scripts.rd_journal as J
    if kind == "det2real":
        sel = J.det2_recipe()
        print("second detector, real data:", J.det2_real(sel["lr"], sel["epochs"], int(a[0])))
        if all((J.DET2_RES / "val" / f"{J.DET2}_lr{sel['lr']:g}_e{sel['epochs']}_s{k}.json").exists() for k in (1, 2, 3)):
            print("gate:", J.det2_gate())
    elif kind == "det2speed":
        import scripts.rd_train as RT
        sys.argv = [sys.argv[0], "--lr", "1e-3", "--epochs", "100", "--seed", "0", "--backbone", J.DET2,
                    "--max-steps", "400", "--no-wandb"]
        RT.main()
    else:
        J.task(kind, *a)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for t in queue():
            print(" ".join(map(str, t)))
    elif sys.argv[1] == "task":
        task(*sys.argv[2:])
