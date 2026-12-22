"""Mini truth test (docs/notes/rd_minitruth_prereg.md): the seed-1 truth runs' existing 10% and 20% checkpoints scored
on the REAL CARRADA TRAIN split (detectors trained on synthetic data only; never val, never test). Spearman of each
proxy vs the final truth score (real val, mean over seeds) over the 36 sets of v4/v5. Inference only.

    python scripts/rd_minitruth.py   -> results/rd_metric/minitruth.json, results/rd_metric/minitruth_vs_truth.png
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
from scripts.rd_metric_v4 import CLASSES, FAMILIES, OUT, STYLE, family, rho  # noqa: E402
from scripts.rd_metric_v5 import LEAK  # noqa: E402
from scripts.rd_train import GPUData, predict  # noqa: E402
from src.rd_detector import CenterNetRD  # noqa: E402
from src.rd_metric import evaluate  # noqa: E402
from src.rd_tasks import RDSplit  # noqa: E402

RUN_DIRS = ("rd_truth", "rd_swap", "rd_step5", "rd_step6", "rd_step7", "rd_step8", "rd_gen")
PCTS = (10, 20)


def run_dir(s):
    hits = [REPO / "data" / d / "runs" / f"{s}_unet_lr0.001_e200_s1" for d in RUN_DIRS]
    hits = [h for h in hits if (h / "ckpt_010.pt").exists()]
    assert len(hits) == 1, (s, hits)
    return hits[0]


def main():
    cfg = yaml.safe_load((REPO / "configs/rd_gate.yaml").read_text())
    dev = torch.device("cuda")
    v4 = json.loads((OUT / "footprint_v4.json").read_text())
    sets = list(v4["sets"])
    assert len(sets) == 36
    data = GPUData(RDSplit("carrada", "train"), dev)
    print(f"real train: {data.n} samples", flush=True)
    model = CenterNetRD(len(CLASSES), cfg["model"]["in_frames"], cfg["model"]["backbone"], cfg["model"]["width"]).to(dev)
    rows = {}
    for s in sets:
        r = {"family": family(s), "leak": s in LEAK, "truth_primary": v4["sets"][s]["truth_primary"],
             "coverage": v4["sets"][s]["v4a@2m_1mps"], "run": str(run_dir(s).relative_to(REPO))}
        for p in PCTS:
            model.load_state_dict(torch.load(run_dir(s) / f"ckpt_{p:03d}.pt", map_location=dev, weights_only=True))
            e = evaluate(predict(model, data, cfg["eval"]["top_k"]), data.gts, CLASSES)
            r[f"proxy{p}"] = e["primary"]
            r.update({f"proxy{p}_{c}": float(np.mean([e[f"centre_ap@{q}/{c}"] for q in (1, 2, 4)])) for c in CLASSES})
        rows[s] = r
        print(f"{s:22s} truth {r['truth_primary']:.4f}  proxy10 {r['proxy10']:.4f}  proxy20 {r['proxy20']:.4f}",
              flush=True)

    def block(ss):
        y = [rows[s]["truth_primary"] for s in ss]
        return {k: rho([rows[s][k] for s in ss], y) for k in ("proxy10", "proxy20", "coverage")}

    clean = [s for s in sets if not rows[s]["leak"]]
    sp = {"all 36": block(sets), f"without leakage-flagged ({len(clean)})": block(clean),
          **{f"without {f}": block([s for s in sets if family(s) != f]) for f in FAMILIES}}
    verdict = {k: {"rho": sp["all 36"][k]["rho"], "pass": sp["all 36"][k]["rho"] >= 0.7} for k in ("proxy10", "proxy20")}
    (OUT / "minitruth.json").write_text(json.dumps({"sets": rows, "spearman": sp, "verdict": verdict}, indent=1))
    print("\nSpearman rho (p) vs truth")
    for g, b in sp.items():
        print(f"  {g:30s} " + "  ".join(f"{k} {x['rho']:+.2f} ({x['p']:.3f}, n {x['n']})" for k, x in b.items()))
    print("verdict:", verdict)

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, k in zip(axs, ("proxy10", "proxy20")):
        for fam, (col, mk) in STYLE.items():
            fs = [s for s in sets if rows[s]["family"] == fam]
            if fs:
                ax.scatter([rows[s][k] for s in fs], [rows[s]["truth_primary"] for s in fs], s=46, c=col, marker=mk,
                           edgecolors=["#191919" if rows[s]["leak"] else "white" for s in fs],
                           linewidths=[1.6 if rows[s]["leak"] else 1.0 for s in fs], label=fam, zorder=3)
        a = sp["all 36"][k]
        ax.set_title(f"{k} (real-train AP at {k[5:]}% of training) vs truth\nrho {a['rho']:+.2f} (p {a['p']:.3f}, "
                     f"n {a['n']})", fontsize=10, color="#191919")
        ax.set_xlabel(f"{k}  (dark outline = leakage-flagged)", fontsize=9, color="#666666")
        ax.set_ylabel("truth score (real val, final, mean over seeds)", fontsize=9, color="#666666")
        ax.grid(color="#e6e6e6", linewidth=0.6, zorder=0)
        for spn in ("top", "right"):
            ax.spines[spn].set_visible(False)
    axs[0].legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "minitruth_vs_truth.png", dpi=120)


if __name__ == "__main__":
    main()
