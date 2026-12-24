"""Journal batch (docs/notes/journal_batch_prereg.md): one entry point for every queued run. Each task calls the
existing, unchanged training code; nothing here changes a recipe, a set or a metric. Real val only, never test.

    python scripts/rd_journal.py task truth <family> <source> <seed>   # part a: more seeds of an existing truth run
    python scripts/rd_journal.py task ladder <source> <seed>            # part d: build (once, locked) + truth run
    python scripts/rd_journal.py task curve <arm> <N> <seed>            # part b: pretrain if needed (c, d, e) + fine-tune
    python scripts/rd_journal.py task recipe <R1..R4> <seed>            # part c: recipe pretrain + fine-tune
    python scripts/rd_journal.py list                                   # the queue, in priority order

Seed s of a fine-tune arm = pretrain seed s + fine-tune seed s (as rd_recipe_prereg.md). Fine-tunes are
scripts/rd_gencurve_ft.py's (real-N, 5,000 steps); run names ft_<arm>_n<N>_unet_lr0.001_e20_s<seed>.
"""
import fcntl
import subprocess
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PY = sys.executable
RUN = "unet_lr0.001_e200_s{s}"
TRUTH = {                                    # family -> script (each wraps scripts/rd_truth_train.py's main())
    "synth": "scripts/rd_truth_train.py", "swap": "scripts/rd_swap_train.py", "engine": "scripts/rd_engine_train.py",
    "engine2": "scripts/rd_engine2_train.py", "step8": "scripts/rd_step8_train.py", "gen": "scripts/rd_gen_train.py"}
INIT = {"a": None, "b": "data/rd_truth/runs/coherent_" + RUN, "c": "data/rd_gen/runs/gen_n{n}_" + RUN,
        "d": "data/rd_gen/runs/gen_simscenes_n{n}_" + RUN, "e": "data/rd_gen/runs/transplant_n{n}_" + RUN,
        **{r: f"data/rd_gen/runs/recipe_{r}_" + RUN for r in ("R1", "R2", "R3", "R4")}}


def sh(*args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([str(a) for a in args], cwd=REPO, check=True)


def pretrain(arm, n, seed):
    if arm == "c":
        sh(PY, "scripts/rd_gen_train.py", "--source", f"gen_n{n}", "--seed", seed)
    elif arm == "d":
        sh(PY, "scripts/rd_gen_simscenes.py", "train", "--source", f"gen_simscenes_n{n}", "--seed", seed)
    elif arm == "e":
        sh(PY, "-c", f"import sys; sys.path.insert(0, '.'); import scripts.rd_transplant as X; X.train({n}, {seed})")
    elif arm.startswith("R"):
        sh(PY, "scripts/rd_recipe.py", "train", "--recipe", arm, "--seed", seed)


def ft(arm, n, seed):
    """scripts/rd_gencurve_ft.py's fine-tune with any arm, N and seed."""
    import scripts.rd_gen_real_scenes as G
    import scripts.rd_gencurve_ft as F
    import scripts.rd_real_n50 as RN
    import scripts.rd_truth_train as T
    init = INIT[arm] and REPO / INIT[arm].format(n=n, s=seed) / "final.pt"
    if init is not None:
        assert init.exists(), f"pretrained detector missing: {init}"
    source = f"ft_{arm}_n{n}"
    T.OUT = {source: G.OUT[f"real_n{n}"]}
    T.SOURCES = (source,)
    T.RDCache = lambda s, split: G.RDCache(f"real_n{n}", split)
    T.build = lambda s: RN.build(n)
    rec = T.recipe
    T.recipe = lambda: (*rec()[:2], F.FT_EPOCHS)
    T.RUNS, T.RESULTS = REPO / "data/rd_gencurve/runs", REPO / "results/rd_gencurve"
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


def ladder(source, seed):
    from src import rd_gapladder as L
    lock = REPO / f"data/rd_journal/locks/build_{source}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as f:                       # one build; the other seeds wait for it
        fcntl.flock(f, fcntl.LOCK_EX)
        L.build(source)
    import scripts.rd_truth_train as T
    T.OUT, T.RDCache, T.build, T.SOURCES = L.OUT, L.RDCache, L.build, tuple(L.OUT)
    T.RUNS, T.RESULTS = REPO / "data/rd_gapladder/runs", REPO / "results/rd_gapladder"
    sys.argv = [sys.argv[0], "--source", source, "--seed", str(seed)]
    T.main()


def task(kind, *a):
    if kind == "truth":
        family, source, seed = a
        if family == "real":                         # the gate's real-data run, selected recipe
            sh(PY, "scripts/rd_train.py", "--lr", "0.001", "--epochs", "200", "--seed", seed)
        else:
            sh(PY, TRUTH[family], "--source", source, "--seed", seed)
    elif kind == "ladder":
        ladder(a[0], int(a[1]))
    elif kind in ("curve", "recipe"):
        arm, n, seed = (a[0], int(a[1]), int(a[2])) if kind == "curve" else (a[0], 25, int(a[1]))
        if arm not in ("a", "b"):
            pretrain(arm, n, seed)
        ft(arm, n, seed)
    else:
        raise SystemExit(f"unknown task {kind}")


def queue():
    """Every task, in priority order d, a, b, c (part e is not queued; see the pre-registration)."""
    q = [("ladder", s, k) for k in (1, 2, 3) for s in ("real_bg_patch_all", "real_patch_shuffled")]
    q += [("truth", "synth", s, k) for s in ("blobs", "spec") for k in (2, 3)]
    q += [("truth", "real", "real", 3), ("truth", "gen", "gen_real_scenes", 3), ("truth", "engine", "eng_objects", 3)]
    q += [("truth", "engine2", f"eng_obj_{c}", k) for c in ("ped", "cyc", "car") for k in (2, 3)]
    q += [("truth", "step8", "real_bg_simobj", k) for k in (2, 3)]
    q += [("truth", "swap", f"swap_{s}", k) for s in ("scenes", "strength", "background", "snr", "windows", "labels")
          for k in (2, 3)]
    curve = {"a": (25, 50, 100, 250), "b": (50, 100, 250), "c": (25, 50, 100, 250), "d": (50, 100), "e": (25, 100)}
    q += [("curve", arm, n, k) for arm, ns in curve.items() for n in ns for k in (2, 3)]
    q += [("recipe", r, k) for r in ("R1", "R2") for k in (2, 3)]
    return q


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for t in queue():
            print(" ".join(map(str, t)))
    elif sys.argv[1] == "task":
        task(*sys.argv[2:])
