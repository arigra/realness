"""Metric v5 = situation coverage x detectability (docs/notes/rd_metric_v5_prereg.md). Per class: coverage = v4a at
2 m / 1 m/s (results/rd_metric/footprint_v4.json); detectability = centre AP (mean over radii 1/2/4) of the real-trained
gate detector (seed 1, as is) on a fixed 2,000-sample subset (default_rng(0)) of the set's training samples, against
the set's own labels. v5 = mean over classes of coverage x detectability. No training; GPU inference only.

    python scripts/rd_metric_v5.py   -> results/rd_metric/footprint_v5.json, footprint_v5_vs_truth.png,
                                        detectability_vs_truth.png
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_metric_v4 import CLASSES, FAMILIES, OUT, PATHS, STYLE, family, rho, truth  # noqa: E402
from scripts.rd_train import GPUData, predict  # noqa: E402
from src.rd_detector import CenterNetRD  # noqa: E402
from src.rd_metric import evaluate  # noqa: E402
from src.rd_tasks import RDSplit, build_carrada_cache  # noqa: E402

JUDGE = REPO / "data/rd_gate/runs/unet_lr0.001_e200_s1/final.pt"
N_SUB = 2000
LEAK = ("real_car_patch", "real_cyc_patch", "real_scene_patch", "real_scene_patch_all", "real_bg_simobj",
        "gen_real_scenes", "gen_n25", "gen_n50", "gen_n100", "gen_n250")
SHOW = ("real half B", "coherent", "tuned", "blobs", "gen_real_scenes")


def subset(npz, pool=None):
    """An RDSplit-like view of N_SUB samples drawn with default_rng(0) from pool (all samples if None)."""
    z = np.load(npz)
    bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
    pool = np.arange(len(z["sample_idx"])) if pool is None else pool
    keep = np.sort(np.random.default_rng(0).choice(pool, N_SUB, replace=False))
    s = RDSplit.__new__(RDSplit)
    s.rd, s.sample_idx = z["rd"], z["sample_idx"][keep]
    s.objects = [z["objs"][bounds[i]:bounds[i + 1]] for i in keep]
    s.keys, s.classes, s.n_doppler_wrap = list(z["keys"][keep]), CLASSES, None
    return s


def detectability(model, split, top_k, dev):
    data = GPUData(split, dev)
    r = evaluate(predict(model, data, top_k), data.gts, CLASSES)
    out = {c: (float(np.mean([r[f"centre_ap@{q}/{c}"] for q in (1, 2, 4)])) if r[f"n_{c}"] else 0.0)
           for c in CLASSES}
    del data
    torch.cuda.empty_cache()
    return out, {c: r[f"n_{c}"] for c in CLASSES}


def main():
    cfg = yaml.safe_load((REPO / "configs/rd_gate.yaml").read_text())
    dev = torch.device("cuda")
    model = CenterNetRD(len(CLASSES), cfg["model"]["in_frames"], cfg["model"]["backbone"], cfg["model"]["width"])
    model.load_state_dict(torch.load(JUDGE, map_location="cpu", weights_only=True))
    model = model.to(dev).eval()
    top_k = cfg["eval"]["top_k"]
    v4 = json.loads((OUT / "footprint_v4.json").read_text())
    tr = truth()
    sets = list(v4["sets"])
    assert len(sets) == 36, len(sets)

    real_npz = build_carrada_cache("train")
    seq = np.array([str(k).split("/")[0] for k in np.load(real_npz)["keys"]])
    half_b = np.nonzero(~np.isin(seq, sorted(set(seq))[0::2]))[0]
    det, nobj = {}, {}
    det["real half B"], nobj["real half B"] = detectability(model, subset(real_npz, half_b), top_k, dev)
    rows = {}
    for s in sets:
        det[s], nobj[s] = detectability(model, subset(PATHS[s] / "train.npz"), top_k, dev)
        cov = v4["coverage"][s]["2m_1mps"]["v4a"]
        rows[s] = {"family": family(s), "leak": s in LEAK, "truth_primary": tr[s][0],
                   "v5": float(np.mean([cov[c] * det[s][c] for c in CLASSES])),
                   "detectability": float(np.mean(list(det[s].values()))),
                   "coverage": float(np.mean(list(cov.values()))),
                   **{f"det_{c}": det[s][c] for c in CLASSES}, **{f"cov_{c}": cov[c] for c in CLASSES}}
        r = rows[s]
        print(f"{s:22s} truth {r['truth_primary']:.4f}  v5 {r['v5']:.3f}  det {r['detectability']:.3f} "
              f"({'/'.join(f'{det[s][c]:.2f}' for c in CLASSES)})  cov {r['coverage']:.3f}", flush=True)

    def block(ss):
        y = [rows[s]["truth_primary"] for s in ss]
        return {k: rho([rows[s][k] for s in ss], y) for k in ("v5", "detectability", "coverage")}

    clean = [s for s in sets if not rows[s]["leak"]]
    sp = {"all 36": block(sets), f"without leakage-flagged ({len(clean)})": block(clean)}
    loo = {f: rho([rows[s]["v5"] for s in sets if family(s) != f],
                  [rows[s]["truth_primary"] for s in sets if family(s) != f]) for f in FAMILIES}
    verdict = {"rho_all": sp["all 36"]["v5"]["rho"], "min_leave_one_out": min(x["rho"] for x in loo.values()),
               "pass": bool(sp["all 36"]["v5"]["rho"] >= 0.6 and all(x["rho"] > 0 for x in loo.values()))}
    (OUT / "footprint_v5.json").write_text(json.dumps(
        {"judge": str(JUDGE.relative_to(REPO)), "n_subset": N_SUB, "leak_flagged": LEAK, "sets": rows,
         "detectability": det, "n_objects_in_subset": nobj, "spearman": sp, "leave_one_family_out_v5": loo,
         "verdict": verdict}, indent=1))

    print("\nSpearman rho (p) vs truth")
    for g, b in sp.items():
        print(f"  {g:30s} " + "  ".join(f"{k} {x['rho']:+.2f} ({x['p']:.3f}, n {x['n']})" for k, x in b.items()))
    print("v5 with each family left out: " + "  ".join(f"{f} {x['rho']:+.2f} ({x['p']:.3f})" for f, x in loo.items()))
    print("per-class detectability (ped/cyc/car):")
    for s in SHOW:
        print(f"  {s:16s} " + "/".join(f"{det[s][c]:.2f}" for c in CLASSES))
    print("verdict:", verdict)
    plot(rows, sp, clean)


def plot(rows, sp, clean):
    sets = list(rows)
    for key, fname, label in (("v5", "footprint_v5_vs_truth.png", "v5 = coverage x detectability"),
                              ("detectability", "detectability_vs_truth.png", "detectability (judge's AP)")):
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        for fam, (col, mk) in STYLE.items():
            fs = [s for s in sets if rows[s]["family"] == fam]
            fs = sorted(fs, key=lambda s: rows[s]["leak"])
            for leak in (False, True):
                ss = [s for s in fs if rows[s]["leak"] == leak]
                if ss:
                    ax.scatter([rows[s][key] for s in ss], [rows[s]["truth_primary"] for s in ss], s=60 if leak else 46,
                               c=col, marker=mk, edgecolors="#191919" if leak else "white",
                               linewidths=1.6 if leak else 1.0, zorder=3,
                               label=fam if ss[0] == fs[0] else None)
        for s in sets:
            if rows[s]["leak"] or s in ("coherent", "tuned", "blobs"):
                ax.annotate(s, (rows[s][key], rows[s]["truth_primary"]), fontsize=7, color="#444444",
                            xytext=(4, 3), textcoords="offset points")
        a, c = sp["all 36"][key], sp[f"without leakage-flagged ({len(clean)})"][key]
        ax.set_title(f"{label} vs truth\nrho {a['rho']:+.2f} (p {a['p']:.3f}, n {a['n']});  without flagged sets "
                     f"{c['rho']:+.2f} (p {c['p']:.3f}, n {c['n']})", fontsize=10, color="#191919")
        ax.set_xlabel(f"{label}  (higher = predicted better);  dark outline = leakage-flagged", fontsize=9,
                      color="#666666")
        ax.set_ylabel("truth score (real val, mean over seeds)", fontsize=9, color="#666666")
        ax.grid(color="#e6e6e6", linewidth=0.6, zorder=0)
        for spn in ("top", "right"):
            ax.spines[spn].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["--plot-only"]:                 # redraw from results/rd_metric/footprint_v5.json
        js = json.loads((OUT / "footprint_v5.json").read_text())
        plot(js["sets"], js["spearman"], [s for s, r in js["sets"].items() if not r["leak"]])
    else:
        main()
