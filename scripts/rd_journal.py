"""Journal batch (docs/notes/journal_batch_prereg.md): one entry point for every queued run. Each task calls the
existing, unchanged training code; nothing here changes a recipe, a set or a metric. Real val only, never test.

    python scripts/rd_journal.py task truth <family> <source> <seed>   # part a: more seeds of an existing truth run
    python scripts/rd_journal.py task ladder <source> <seed>            # part d: build (once, locked) + truth run
    python scripts/rd_journal.py task curve <arm> <N> <seed>            # part b: pretrain if needed (c, d, e) + fine-tune
    python scripts/rd_journal.py task recipe <R1..R4> <seed>            # part c: recipe pretrain + fine-tune
    python scripts/rd_journal.py list                                   # the queue, in priority order

Batch 2 (docs/notes/journal_batch2_prereg.md), appended before the recipe stage, which stays last:
    task curve2 <a|b> <N> <draw> <seed>    # A: arms a/b on resampled real subsets (draw 1, 2; draw 0 = original)
    task truth step6 real_scene_patch <s>  # B: step 6 seeds 2-3
    task det2grid <lr> <epochs>            # C: second detector (ResNet-18 CenterNet, stride 2), real-data grid, seed 0
    task det2 <family> <source> <seed>     # C: second detector truth runs (real: its gate seeds), after its val gate
    task a55k <N> <seed>                   # D: arm a with 55,000 steps (= 50,000 pretrain + 5,000 fine-tune)

Seed s of a fine-tune arm = pretrain seed s + fine-tune seed s (as rd_recipe_prereg.md). Fine-tunes are
scripts/rd_gencurve_ft.py's (real-N, 5,000 steps); run names ft_<arm>_n<N>_unet_lr0.001_e20_s<seed>.
"""
import fcntl
import importlib
import json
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
    "engine2": "scripts/rd_engine2_train.py", "step8": "scripts/rd_step8_train.py", "gen": "scripts/rd_gen_train.py",
    "step6": "scripts/rd_step6_train.py"}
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


# ------------------------------------------------------------------ batch 2 (docs/notes/journal_batch2_prereg.md)
DET2 = "resnet18"                                            # src/rd_detector.py ResNet18Backbone (gate fallback a)
DET2_GRID = ((3e-4, 100), (3e-4, 200), (1e-3, 100), (1e-3, 200))
DET2_WRAP = {"synth": "scripts.rd_truth_train", "step6": "scripts.rd_step6_train", "step7": "scripts.rd_step7_train",
             "engine2": "scripts.rd_engine2_train", "gen": "scripts.rd_gen_train"}
DET2_RUNS, DET2_RES = REPO / "data/rd_det2/runs", REPO / "results/rd_det2"
A55K_EPOCHS = 220                                            # x 250 steps = 55,000 steps


def _locked(name, fn):
    """Run fn under an exclusive lock (other jobs needing the same run wait for it, then find it complete)."""
    lock = REPO / f"data/rd_journal/locks/{name}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        return fn()


def subset_draw(n, draw):
    """real_n<N>_d<draw>: radSeq's subset method (scripts/make_radial_subset.py: the first N of
    default_rng(draw).permutation of the 1,005 train windows; draw 0 reproduces data/carrada_seq_n<N>), built as
    scripts/rd_real_n50.py builds real_n<N> (same samples t = 4..7, repeat to 8,016, same monitoring val)."""
    import numpy as np
    import scripts.rd_gen_real_scenes as G
    import scripts.rd_real_n50 as RN
    name = f"real_n{n}_d{draw}"
    out = G.OUT[f"real_n{n}"].parent.parent / name / "rd_task"
    G.OUT[name] = out

    def build():
        if (out / "info.json").exists():
            return
        out.mkdir(parents=True, exist_ok=True)
        full = torch.load(RN.RADSEQ / "data/carrada_seq/train_labels.pt", weights_only=False)["meta"]
        tr = [full[i] for i in sorted(np.random.default_rng(draw).permutation(len(full))[:n].tolist())]
        info = {"source": name, "draw": draw, "method": "sorted(default_rng(draw).permutation(1005)[:N])",
                "windows": [(w["recording"], w["samples"][0]) for w in tr],
                "recordings": len({w["recording"] for w in tr})}
        for split, (rd, sample_idx, keys, objs) in {"train": RN.part("train", tr, RN.N_SAMPLES),
                                                    "val": RN.part("val", RN.windows("val", RN.N_VAL, n))}.items():
            n_obj = np.array([len(o) for o in objs])
            flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
            tmp = out / f"{split}.tmp.npz"
            np.savez(tmp, rd=rd, sample_idx=np.array(sample_idx), keys=np.array(keys), n_obj=n_obj, objs=flat)
            tmp.rename(out / f"{split}.npz")
            info.update({f"{split}_samples": len(sample_idx), f"{split}_distinct_samples": len(set(sample_idx)),
                         f"{split}_objects_by_class": np.bincount(flat[:, 0], minlength=3).tolist()})
        (out / "info.json").write_text(json.dumps(info, indent=1))
    _locked(f"build_{name}", build)
    return name


def ft2(init, real_set, source, seed, epochs):
    """ft() with any real set, run name and length (ft() itself is left unchanged for the queued batch-1 tasks)."""
    import scripts.rd_gen_real_scenes as G
    import scripts.rd_truth_train as T
    if init is not None:
        assert init.exists(), f"pretrained detector missing: {init}"
    T.OUT = {source: G.OUT[real_set]}
    T.SOURCES = (source,)
    T.RDCache = lambda s, split: G.RDCache(real_set, split)
    T.build = lambda s: G.OUT[real_set]
    rec = T.recipe
    T.recipe = lambda: (*rec()[:2], epochs)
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


def det2_real(lr, epochs, seed):
    """scripts/rd_train.py's real-data run with the second detector, into data/rd_det2 and results/rd_det2."""
    def run():
        import scripts.rd_train as RT
        RT.RUNS, RT.RESULTS = DET2_RUNS, DET2_RES
        sys.argv = [sys.argv[0], "--lr", f"{lr:g}", "--epochs", str(epochs), "--seed", str(seed), "--backbone", DET2]
        RT.main()
    _locked(f"det2_real_lr{lr:g}_e{epochs}_s{seed}", run)
    return json.loads((DET2_RES / "val" / f"{DET2}_lr{lr:g}_e{epochs}_s{seed}.json").read_text())["primary"]


def det2_recipe():
    """The second detector's recipe: max real-val primary over DET2_GRID at seed 0 (ties: lower lr, fewer epochs),
    written once to results/rd_det2/selected.json, before any synthetic source."""
    p = DET2_RES / "selected.json"

    def select():
        if p.exists():
            return
        sc = {k: det2_real(*k, 0) for k in DET2_GRID}
        lr, ep = max(sc, key=lambda k: (sc[k], -k[0], -k[1]))
        p.write_text(json.dumps({"backbone": DET2, "lr": lr, "epochs": ep, "grid": {f"lr{k[0]:g}_e{k[1]}": v
                                 for k, v in sc.items()}, "rule": "max val primary; ties: lower lr, fewer epochs"},
                                indent=1))
    _locked("det2_select", select)
    return json.loads(p.read_text())


def det2_gate():
    """As rd_gate_prereg.md: each of seeds 1-2 >= 0.90 x TMVA-Net's val primary (results/rd_gate/gate.json bar);
    split -> seed 3, 2 of 3 must pass."""
    sel = det2_recipe()
    bar = json.loads((REPO / "results/rd_gate/gate.json").read_text())["bar"]
    s = {k: det2_real(sel["lr"], sel["epochs"], k) for k in (1, 2)}
    if sum(v >= bar for v in s.values()) == 1:
        s[3] = det2_real(sel["lr"], sel["epochs"], 3)
    decision = "PASS" if sum(v >= bar for v in s.values()) >= 2 else "FAIL"
    (DET2_RES / "gate.json").write_text(json.dumps({"decision": decision, "bar": bar, "seed_val_primary": s,
                                                    "selected": sel}, indent=1))
    return decision


def det2(family, source, seed):
    if det2_gate() != "PASS":
        print("second detector FAILED its val gate: no synthetic run (journal_batch2_prereg.md, part C)")
        return
    sel = det2_recipe()
    if family == "real":
        det2_real(sel["lr"], sel["epochs"], seed)
        return
    importlib.import_module(DET2_WRAP[family])               # the family's own OUT / RDCache / build patches
    import scripts.rd_truth_train as T
    T.recipe = lambda: (DET2, float(sel["lr"]), int(sel["epochs"]))
    T.RUNS, T.RESULTS = DET2_RUNS, DET2_RES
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
    elif kind == "curve2":                                   # batch 2, A
        arm, n, draw, seed = a[0], int(a[1]), int(a[2]), int(a[3])
        init = None if arm == "a" else REPO / INIT["b"].format(n=n, s=seed) / "final.pt"
        import scripts.rd_gencurve_ft as F
        ft2(init, subset_draw(n, draw), f"ft_{arm}_n{n}_d{draw}", seed, F.FT_EPOCHS)
    elif kind == "a55k":                                     # batch 2, D
        n, seed = int(a[0]), int(a[1])
        ft2(None, f"real_n{n}", f"ft_a55k_n{n}", seed, A55K_EPOCHS)
    elif kind == "det2grid":                                 # batch 2, C
        det2_real(float(a[0]), int(a[1]), 0)
    elif kind == "det2":
        det2(a[0], a[1], int(a[2]))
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
    # batch 2 (docs/notes/journal_batch2_prereg.md): A, B, C, D, appended after batch 1; the recipe stage stays last
    q += [("curve2", arm, n, draw, k) for draw in (1, 2) for n in (25, 50) for k in (1, 2, 3) for arm in ("a", "b")]
    q += [("truth", "step6", "real_scene_patch", k) for k in (2, 3)]
    q += [("det2grid", lr, ep) for lr, ep in (("0.0003", 100), ("0.0003", 200), ("0.001", 100), ("0.001", 200))]
    q += [("det2", "real", "real", k) for k in (1, 2, 3)]
    q += [("det2", fam, s, k) for fam, s in (("synth", "coherent"), ("synth", "tuned"), ("engine2", "eng_obj_ped"),
                                              ("step7", "real_scene_simobj"), ("step7", "real_scene_patch_all"),
                                              ("step6", "real_scene_patch"), ("gen", "gen_real_scenes"))
          for k in (1, 2, 3)]
    q += [("a55k", n, k) for n in (25, 50) for k in (1, 2, 3)]
    q += [("recipe", r, k) for r in ("R1", "R2") for k in (2, 3)]
    return q


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for t in queue():
            print(" ".join(map(str, t)))
    elif sys.argv[1] == "task":
        task(*sys.argv[2:])
