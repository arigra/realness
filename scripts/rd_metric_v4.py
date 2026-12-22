"""Metric v4, one-directional situation coverage (docs/notes/rd_metric_v4_prereg.md). A real CARRADA training object
(class, range m, signed radial speed m/s) is covered if the synthetic set's training labels hold an object of the same
class within the tolerance (v4a); v4b also needs that object's range and Doppler extents (v1's label-box extents)
within +-50% of the real one's. Score = mean over the 3 classes of the covered share. Spearman vs the truth score
(mean over seeds) next to FID, leave-one-family-out, sensitivity over tolerances. CPU only; labels only.

    python scripts/rd_metric_v4.py   -> results/rd_metric/footprint_v4.json, results/rd_metric/footprint_v4_vs_truth.png
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import rd_engine, rd_engine2, rd_reverse, rd_step5, rd_step6, rd_step7, rd_step8, rd_swaps, rd_synth  # noqa
from src.rd_tasks import build_carrada_cache  # noqa: E402

CLASSES = ("pedestrian", "cyclist", "car")
OUT = REPO / "results" / "rd_metric"
R_M, V_MS, V0 = 0.195, 0.42, 32
MAIN = (2.0, 1.0)
TOLS = ((1.0, 0.5), (2.0, 1.0), (4.0, 2.0))
EXTENT = 0.5
TRUTH_DIRS = ("rd_truth", "rd_swap", "rd_step5", "rd_step6", "rd_step7", "rd_step8", "rd_gen")
RUN = re.compile(r"^(.+)_unet_lr0\.001_e200_s(\d+)\.json$")
GEN = ("gen_real_scenes", "gen_n25", "gen_n50", "gen_n100", "gen_n250")
PATHS = {**rd_synth.OUT, **rd_swaps.OUT, **rd_reverse.OUT, **rd_engine.OUT, **rd_engine2.OUT, **rd_step5.OUT,
         **rd_step6.OUT, **rd_step7.OUT, **rd_step8.OUT,
         **{s: rd_synth.SIMS / f"current/carrada/dit_gen/{s}/rd_task" for s in GEN}}
FAMILIES = {"reference": lambda s: s in ("coherent", "tuned", "spec", "blobs"),
            "one-way": lambda s: s.startswith("swap_"), "reverse": lambda s: s.startswith("rev_"),
            "engine": lambda s: s.startswith("eng_"), "step5": lambda s: s in rd_step5.SETS,
            "real-scene": lambda s: s in rd_step6.SETS + rd_step7.SETS + rd_step8.SETS,
            "generative": lambda s: s in GEN}
STYLE = {"reference": ("#257de0", "o"), "one-way": ("#f47230", "s"), "reverse": ("#00b894", "^"),
         "engine": ("#f2a600", "D"), "step5": ("#a05cd6", "P"), "real-scene": ("#e0457b", "X"),
         "generative": ("#5c5c5c", "v")}
SHOW = ("real floor", "coherent", "tuned", "gen_real_scenes")


def family(s):
    return next(f for f, sel in FAMILIES.items() if sel(s))


def objects(npz, mask=None):
    """(n, 5) [cls, r1, d1, r2, d2] of the samples in mask (all if None), labels only."""
    z = np.load(npz)
    o, n = z["objs"].reshape(-1, 5), z["n_obj"]
    if mask is not None:
        o = o[np.repeat(mask, n)]
    return o


def table(o):
    """{class: unique (range m, speed m/s, range extent, Doppler extent) rows, with counts}."""
    out = {}
    for k, c in enumerate(CLASSES):
        x = o[o[:, 0] == k].astype(float)
        f = np.stack([(x[:, 1] + x[:, 3]) / 2 * R_M, ((x[:, 2] + x[:, 4]) / 2 - V0) * V_MS,
                      x[:, 3] - x[:, 1] + 1, x[:, 4] - x[:, 2] + 1], 1)
        out[c] = np.unique(f, axis=0, return_counts=True)
    return out


def coverage(real, syn, tol, footprint):
    """Covered share of the real objects of each class (counts weight the unique rows)."""
    dr, dv = tol
    out = {}
    for c in CLASSES:
        (ru, rn), (su, _) = real[c], syn[c]
        if not len(su):
            out[c] = 0.0
            continue
        hit = np.zeros(len(ru), bool)
        for a in range(0, len(ru), 512):
            q = ru[a:a + 512, None, :]
            m = (np.abs(q[..., 0] - su[None, :, 0]) <= dr + 1e-9) & (np.abs(q[..., 1] - su[None, :, 1]) <= dv + 1e-9)
            if footprint:
                for j in (2, 3):
                    m &= (np.abs(su[None, :, j] - q[..., j]) <= EXTENT * q[..., j] + 1e-9)
            hit[a:a + 512] = m.any(1)
        out[c] = float((hit * rn).sum() / rn.sum())
    return out


def truth():
    runs = {}
    for d in TRUTH_DIRS:
        for p in sorted((REPO / "results" / d / "val").glob("*.json")):
            m = RUN.match(p.name)
            if m:
                runs.setdefault(m.group(1), []).append(json.loads(p.read_text())["primary"])
    return {s: (float(np.mean(v)), len(v)) for s, v in runs.items()}


def rho(x, y):
    r = spearmanr(x, y)
    return {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 4), "n": len(x)}


def main():
    tr = truth()
    sets = [s for s in tr if s in PATHS]
    missing = sorted(set(tr) - set(sets))
    assert not missing, f"truth-scored sets without a cache path: {missing}"

    real_npz = build_carrada_cache("train")
    keys = np.load(real_npz)["keys"]
    seq = np.array([str(k).split("/")[0] for k in keys])
    a_mask = np.isin(seq, sorted(set(seq))[0::2])
    real = table(objects(real_npz))
    half_a, half_b = table(objects(real_npz, a_mask)), table(objects(real_npz, ~a_mask))
    n_real = {c: int(real[c][1].sum()) for c in CLASSES}
    print("real training objects:", n_real, flush=True)

    rows = {}
    cov = {}
    for s in ["real floor"] + sets:
        if s == "real floor":
            ref, syn = half_a, half_b
        else:
            ref, syn = real, table(objects(PATHS[s] / "train.npz"))
        cov[s] = {f"{t[0]:g}m_{t[1]:g}mps": {v: coverage(ref, syn, t, v == "v4b") for v in ("v4a", "v4b")}
                  for t in TOLS}
        if s == "real floor":
            continue
        r = {"family": family(s), "truth_primary": tr[s][0], "truth_seeds": tr[s][1]}
        for tk, d in cov[s].items():
            for v, pc in d.items():
                r[f"{v}@{tk}"] = float(np.mean(list(pc.values())))
        rp = REPO / "results" / "rd_realism" / f"{s}.json"
        if rp.exists():
            r["fid_inception"] = json.loads(rp.read_text())["fid_inception"]
        rows[s] = r
        print(f"{s:22s} truth {r['truth_primary']:.4f}  " + "  ".join(
            f"{k} {x:.3f}" for k, x in r.items() if k.startswith("v4")), flush=True)

    mk = f"{MAIN[0]:g}m_{MAIN[1]:g}mps"
    groups = {"all": lambda s: True, **{f"without {f}": (lambda f: lambda s: family(s) != f)(f) for f in FAMILIES}}
    fid_sets = [s for s in rows if "fid_inception" in rows[s]]
    sp = {}
    for label, pool in (("all sets", list(rows)), ("sets with FID", fid_sets)):
        sp[label] = {}
        for g, sel in groups.items():
            ss = [s for s in pool if sel(s)]
            if len(ss) < 4 or (label == "sets with FID" and len(ss) == len(pool) and g != "all"):
                continue
            y = [rows[s]["truth_primary"] for s in ss]
            b = {f"{v}@{t[0]:g}m_{t[1]:g}mps": rho([rows[s][f"{v}@{t[0]:g}m_{t[1]:g}mps"] for s in ss], y)
                 for t in TOLS for v in ("v4a", "v4b")}
            if label == "sets with FID":
                b["fid_inception"] = rho([rows[s]["fid_inception"] for s in ss], y)
            sp[label][g] = b
    verdict = {}
    for v in ("v4a", "v4b"):
        k = f"{v}@{mk}"
        allr = sp["all sets"]["all"][k]["rho"]
        loo = {g: b[k]["rho"] for g, b in sp["all sets"].items() if g != "all"}
        verdict[v] = {"rho_all": allr, "min_leave_one_out": min(loo.values()),
                      "pass": bool(allr >= 0.6 and all(x > 0 for x in loo.values()))}
    per_class = {s: cov[s][mk] for s in SHOW}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "footprint_v4.json").write_text(json.dumps(
        {"n_real_objects": n_real, "sets": rows, "coverage": cov, "per_class_main": per_class, "spearman": sp,
         "verdict": verdict}, indent=1))

    for label, blocks in sp.items():
        print(f"\nSpearman rho (p) vs truth, {label}")
        for g, b in blocks.items():
            print(f"  {g:20s} n={next(iter(b.values()))['n']:2d}  " + "  ".join(
                f"{k} {x['rho']:+.2f} ({x['p']:.3f})" for k, x in b.items()))
    print("\nper-class coverage at 2 m / 1 m/s (ped, cyc, car)")
    for s, d in per_class.items():
        print(f"  {s:16s} " + "  ".join(f"{v} " + "/".join(f"{d[v][c]:.2f}" for c in CLASSES) for v in d))
    print("\nverdict:", verdict)

    panels = [(f"v4a@{mk}", "v4a (2 m, 1 m/s)"), (f"v4b@{mk}", "v4b (+ footprint ±50%)"),
              ("fid_inception", "FID (Inception)")]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (k, name) in zip(axs, panels):
        ss = [s for s in rows if k in rows[s]]
        for fam, (col, m) in STYLE.items():
            fs = [s for s in ss if rows[s]["family"] == fam]
            if fs:
                ax.scatter([rows[s][k] for s in fs], [rows[s]["truth_primary"] for s in fs], s=46, c=col, marker=m,
                           edgecolors="white", linewidths=1.0, label=fam, zorder=3)
        for s in ("coherent", "tuned", "gen_real_scenes", "real_scene_patch_all"):
            if s in ss:
                ax.annotate(s, (rows[s][k], rows[s]["truth_primary"]), fontsize=7, color="#444444",
                            xytext=(4, 3), textcoords="offset points")
        r = rho([rows[s][k] for s in ss], [rows[s]["truth_primary"] for s in ss])
        ax.set_title(f"{name} vs truth\nrho {r['rho']:+.2f} (p {r['p']:.3f}, n {r['n']})", fontsize=10,
                     color="#191919")
        ax.set_xlabel(name + ("  (lower = more real)" if k == "fid_inception" else "  (higher = more covered)"),
                      fontsize=9, color="#666666")
        ax.set_ylabel("truth score (real val, mean over seeds)", fontsize=9, color="#666666")
        ax.grid(color="#e6e6e6", linewidth=0.6, zorder=0)
        for spn in ("top", "right"):
            ax.spines[spn].set_visible(False)
    axs[0].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("Metric v4: one-directional situation coverage vs truth test, next to FID", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "footprint_v4_vs_truth.png", dpi=120)


if __name__ == "__main__":
    main()
