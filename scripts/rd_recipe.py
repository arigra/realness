"""Scene-recipe test (docs/notes/rd_recipe_prereg.md): does the coherent simulator's SCENE RECIPE matter at N=25?
Same simulator (src/coherent_sim.py via src/rd_synth.py's CoherentBoxes, unchanged), same seeds (SEED0 + i, so the
static clutter and noise streams start as in the coherent set), same 1,002 x 12-frame train / 100 val sequences,
boxes and input normalisation as src/rd_synth.build. Only the objects' sampler changes:

  R1 fit    per-class range and radial-speed KDEs, class mix and objects-per-scene fitted to the real-25 train labels
            (the 100 distinct samples of real_n25); each object is a fresh draw, azimuth and RCS stay default
  R2 wide   default, initial range U(1, 50) m and each class's speed interval widened 1.5x about its centre
  R3 close  half of the cars at initial range U(3, 15) m with speed U(1, 5) m/s, the rest default
  R4 weak   class mix 40% pedestrian / 40% cyclist / 20% car, the rest default

    python scripts/rd_recipe.py build --recipe R1                 # the set (GPU, as the coherent set)
    python scripts/rd_recipe.py train --recipe R1 --seed 1        # synthetic-only truth run (50,000 steps)
    python scripts/rd_recipe.py ft --recipe R1 --seed 1           # real-25 fine-tune, 5,000 steps, like arm b
    python scripts/rd_recipe.py ft --recipe b --seed 2            # arm b: from coherent seed s, fine-tune seed s
    python scripts/rd_recipe.py report
Real val only, never test.
"""
import argparse
import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import coherent_sim as cs  # noqa: E402
from src import rd_synth as S  # noqa: E402
from src.rd_tasks import N_FRAMES  # noqa: E402

RECIPES = ("R1", "R2", "R3", "R4")
N = 25
OUT = {f"recipe_{r}": S.SIMS / f"current/carrada/recipe/recipe_{r}/rd_task" for r in RECIPES}
SPEEDS = {1: (0.5, 2.0), 2: (2.5, 8.0), 3: (2.0, 11.0)}                     # CarradaScenario defaults
RCS = {1: (-4.0, 4.0), 2: (2.0, 4.0), 3: (10.0, 4.0)}
SIZE = {1: (0.5, 0.5, 1.8), 2: (1.7, 0.6, 1.8), 3: (4.5, 1.8, 1.5)}
NAME = {1: ("pedestrian", "pedestrian"), 2: ("cyclist", "bicycle"), 3: ("car", "vehicle")}
R_LIM = (3.0, 48.0)                                                         # R1 range support (m)


def widen(lo, hi, f=1.5):
    c, h = (lo + hi) / 2, (hi - lo) / 2 * f
    return max(0.1, c - h), c + h


# ------------------------------------------------------------- R1: fit to real-25 labels

def fit_real():
    """Distinct real-25 train samples (real_n25 repeats 100 samples to 8,016): per class range and radial speed
    of the box centres, class counts, objects-per-sample counts."""
    import scripts.rd_gen_real_scenes as G
    c = G.RDCache(f"real_n{N}", "train")
    uniq = dict(zip(c.keys, c.objects))
    objs = list(uniq.values())
    f = np.concatenate(objs)
    r = (f[:, 1] + f[:, 3]) / 2 * cs.CARRADA_SPEC.range_res_m
    v = ((f[:, 2] + f[:, 4]) / 2 - cs.CARRADA_SPEC.zero_doppler_bin) * cs.CARRADA_SPEC.velocity_res_mps
    per = {k + 1: {"range": r[f[:, 0] == k].tolist(), "vr": v[f[:, 0] == k].tolist()} for k in range(3)}
    return {"samples": len(objs), "n_obj": np.bincount([len(o) for o in objs]).tolist(),
            "class_counts": np.bincount(f[:, 0], minlength=3).tolist(), "per_class": per}


def kde_draw(rnd, values, lo=-math.inf, hi=math.inf):
    """One draw from a Gaussian KDE (Silverman bandwidth) of values, redrawn until inside [lo, hi]."""
    x = torch.tensor(values, dtype=torch.float32)
    bw = 1.06 * float(x.std()) * len(values) ** (-0.2) if len(values) > 1 else 0.5
    bw = max(bw, 0.05)
    for _ in range(100):
        y = float(x[int(rnd.randint(len(values)))]) + bw * float(rnd.n(0.0, 1.0))
        if lo <= y <= hi:
            return y
    return min(max(y, lo), hi)


# ------------------------------------------------------------- simulators

def simulator(recipe, seed, fit=None):
    Base = S._coherent_cls()
    sc = cs.CarradaScenario()
    if recipe == "R2":
        sc = dataclasses.replace(sc, initial_range_m=(1.0, 50.0), pedestrian_speed_mps=widen(*sc.pedestrian_speed_mps),
                                 cyclist_speed_mps=widen(*sc.cyclist_speed_mps), car_speed_mps=widen(*sc.car_speed_mps))
    if recipe == "R4":
        sc = dataclasses.replace(sc, class_weights=(0.4, 0.4, 0.2))

    class Recipe(Base):
        def _objects(self):
            if recipe == "R3":
                return self._objects_r3()
            if recipe == "R1":
                return self._objects_r1()
            return super()._objects()

        def _objects_r3(self):                      # CarradaSimulator._objects, cars split close-slow / default
            if float(self.rnd.u(0, 1)) < self.sc.p_empty:
                return []
            n = 2 if float(self.rnd.u(0, 1)) < self.sc.two_object_probability else 1
            out = []
            for oid in range(n):
                cls = self.rnd.choice(self.sc.class_weights) + 1
                spd, rng = SPEEDS[cls], self.sc.initial_range_m
                if cls == 3 and float(self.rnd.u(0, 1)) < 0.5:
                    spd, rng = (1.0, 5.0), (3.0, 15.0)
                out.append(self._make_object(oid, NAME[cls][0], cls, NAME[cls][1], spd, rng, self.sc.azimuth_deg,
                                             RCS[cls], SIZE[cls]))
            return out

        def _objects_r1(self):
            n = self.rnd.choice(fit["n_obj"])
            return [self._fitted_object(oid, self.rnd.choice(fit["class_counts"]) + 1) for oid in range(n)]

        def _fitted_object(self, oid, cls):
            """Range and radial speed from the class KDEs; speed from the class default interval (raised to |v_r| if
            smaller), heading set so the radial speed at t = 0 is v_r; azimuth U(-60, 60) deg, RCS default."""
            pc = fit["per_class"][cls]
            for _ in range(self.max_object_sampling_attempts):
                r0 = kde_draw(self.rnd, pc["range"], *R_LIM)
                vr = kde_draw(self.rnd, pc["vr"])
                az = math.radians(float(self.rnd.u(*self.sc.azimuth_deg)))
                s = max(float(self.rnd.u(*SPEEDS[cls])), abs(vr))
                side = 1.0 if float(self.rnd.u(0, 1)) < 0.5 else -1.0
                heading = az + side * math.acos(max(-1.0, min(1.0, -vr / s)))   # v_app = -s cos(heading - az)
                obj = cs.RadarObject(oid, NAME[cls][0], cls, NAME[cls][1], r0 * math.sin(az), r0 * math.cos(az),
                                     heading, s, float(self.rnd.n(*RCS[cls])), *SIZE[cls],
                                     gait_phase=float(self.rnd.u(0.0, cs.TAU)))
                if self._trajectory_is_safe(obj):
                    break
                self._trajectory_rejections += 1
            else:
                raise RuntimeError(f"no safe fitted {NAME[cls][0]} trajectory")
            if cls == 3:
                obj.template = cs._make_vehicle_template(obj, self.rnd)
            elif cls == 1:
                obj.template = {"phase0": self.rnd.u(0.0, cs.TAU, (9,)), "scint_db": self.rnd.n(0.0, 2.5, (9,))}
            else:
                obj.template = {"phase0": self.rnd.u(0.0, cs.TAU, (30,)), "scint_db": self.rnd.n(0.0, 2.5, (30,)),
                                "rim_theta0": torch.arange(12, dtype=torch.float32) * (cs.TAU / 12.0)
                                + float(self.rnd.u(0.0, cs.TAU))}
            return obj

    g = torch.Generator().manual_seed(seed)
    return Recipe(seq_len=S.SEQ_LEN, generator=g, device=torch.device("cuda"), scenario=sc)


# ------------------------------------------------------------- build / train / fine-tune

def build(recipe, n_seq=None):
    """As src/rd_synth.build (same seeds, frames, boxes, normalisation), with this recipe's object sampler."""
    source = f"recipe_{recipe}"
    out = OUT[source]
    if (out / "info.json").exists() and n_seq is None:
        print(f"{out} exists")
        return
    fit = fit_real() if recipe == "R1" else None
    mu_r, sd_r = S.real_input_stats()
    parts = {}
    for split in ("train", "val"):
        ns = n_seq or (S.N_TRAIN_SEQ if split == "train" else S.N_VAL_SEQ)
        rd = np.zeros((ns * S.SEQ_LEN, S.R, S.D), np.float32)
        keys, sample_idx, objs = [], [], []
        for i in range(ns):
            o = simulator(recipe, S.SEED0[split] + i, fit).gen_sequence()
            rd[i * S.SEQ_LEN:(i + 1) * S.SEQ_LEN] = o["x"].float().cpu().numpy()
            for t in range(N_FRAMES - 1, S.SEQ_LEN):
                sample_idx.append(i * S.SEQ_LEN + t)
                keys.append(f"{source}/{i:05d}/{t:02d}")
                objs.append(S._objects(o["labels"][t]))
            if i % 100 == 0:
                print(f"{source} {split}: {i}/{ns}", flush=True)
        parts[split] = (rd, sample_idx, keys, objs)
    if n_seq is not None:
        return parts
    mu_s, sd_s = float(parts["train"][0].mean()), float(parts["train"][0].std())
    out.mkdir(parents=True, exist_ok=True)
    info = {"source": source, "code_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
            "coherent_sim_md5": hashlib.md5((REPO / "src/coherent_sim.py").read_bytes()).hexdigest(),
            "source_train_mean": mu_s, "source_train_std": sd_s, "real_train_input_mean": mu_r,
            "real_train_input_std": sd_r, "fit": fit and {k: v for k, v in fit.items() if k != "per_class"}}
    for split, (rd, sample_idx, keys, objs) in parts.items():
        rd = (rd - mu_s) / sd_s * sd_r + mu_r
        n_obj = np.array([len(o) for o in objs])
        flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, rd=rd.astype(np.float32), sample_idx=np.array(sample_idx), keys=np.array(keys), n_obj=n_obj,
                 objs=flat)
        tmp.rename(out / f"{split}.npz")
        info.update({f"{split}_samples": len(sample_idx), f"{split}_objects": int(n_obj.sum()),
                     f"{split}_frames_with_objects": float((n_obj > 0).mean()),
                     f"{split}_objects_by_class": np.bincount(flat[:, 0], minlength=3).tolist()})
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


class RDCache(S.RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def _built(source, force=False):
    assert (OUT[source] / "info.json").exists(), f"{OUT[source]} not built yet"
    return OUT[source]


def train(recipe, seed):
    import scripts.rd_truth_train as T
    T.OUT, T.RDCache, T.build, T.SOURCES = OUT, RDCache, _built, tuple(OUT)
    T.RUNS, T.RESULTS = REPO / "data/rd_gen/runs", REPO / "results/rd_gen"
    sys.argv = [sys.argv[0], "--source", f"recipe_{recipe}", "--seed", str(seed)]
    T.main()


def init_path(arm, seed):
    if arm == "b":
        return REPO / f"data/rd_truth/runs/coherent_unet_lr0.001_e200_s{seed}/final.pt"
    return REPO / f"data/rd_gen/runs/recipe_{arm}_unet_lr0.001_e200_s{seed}/final.pt"


def ft(arm, seed):
    """scripts/rd_gencurve_ft.py's fine-tune (real-25, FT_EPOCHS = 5,000 steps), from this arm's seed-s pretrained
    detector, with fine-tune seed s. Run name ft_<arm>_n25_..._s<seed> (arm b seed 1 is the existing run)."""
    import scripts.rd_gen_real_scenes as G
    import scripts.rd_gencurve_ft as F
    import scripts.rd_real_n50 as RN
    import scripts.rd_truth_train as T
    init = init_path(arm, seed)
    assert init.exists(), f"pretrained detector missing: {init}"
    source = f"ft_{arm}_n{N}"
    T.OUT = {source: G.OUT[f"real_n{N}"]}
    T.SOURCES = (source,)
    T.RDCache = lambda s, split: G.RDCache(f"real_n{N}", split)
    T.build = lambda s: RN.build(N)
    rec = T.recipe
    T.recipe = lambda: (*rec()[:2], F.FT_EPOCHS)
    T.RUNS, T.RESULTS = REPO / "data/rd_gencurve/runs", REPO / "results/rd_gencurve"
    base = T.CenterNetRD

    def model(*args):
        m = base(*args)
        m.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
        print(f"initialised from {init}", flush=True)
        return m

    T.CenterNetRD = model
    sys.argv = [sys.argv[0], "--source", source, "--seed", str(seed)]
    T.main()


def report():
    """Real val primary per arm and seed: synthetic-only (pretrain) and after the real-25 fine-tune."""
    rows = {}
    for arm in ("b",) + RECIPES:
        pre = "results/rd_truth/val/coherent" if arm == "b" else f"results/rd_gen/val/recipe_{arm}"
        for s in (1, 2, 3):
            r = {}
            for k, p in (("synthetic_only", f"{pre}_unet_lr0.001_e200_s{s}.json"),
                         ("ft", f"results/rd_gencurve/val/ft_{arm}_n{N}_unet_lr0.001_e20_s{s}.json")):
                if (REPO / p).exists():
                    r[k] = json.loads((REPO / p).read_text())["primary"]
            if r:
                rows.setdefault(arm, {})[s] = r
    print(f"{'arm':4s} {'seed':>4s} {'synthetic only':>15s} {'+ real-25 ft':>13s}")
    for arm, d in rows.items():
        for s, r in d.items():
            print(f"{arm:4s} {s:4d} {r.get('synthetic_only', float('nan')):15.4f} {r.get('ft', float('nan')):13.4f}")
        ft_ = [r["ft"] for r in d.values() if "ft" in r]
        if ft_:
            print(f"{arm:4s} mean {'':15s} {np.mean(ft_):13.4f}  (n={len(ft_)})")
    (REPO / "results/rd_recipe").mkdir(parents=True, exist_ok=True)
    (REPO / "results/rd_recipe/report.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("build", "train", "ft", "report"))
    ap.add_argument("--recipe", choices=("b",) + RECIPES)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.stage == "build":
        build(a.recipe)
    elif a.stage == "train":
        train(a.recipe, a.seed)
    elif a.stage == "ft":
        ft(a.recipe, a.seed)
    else:
        report()
