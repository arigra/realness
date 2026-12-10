"""Step 5 checks (docs/notes/rd_step5_prereg.md), asked by Ari after the results, before trusting them. Never test.

1. examples   real_car_patch / real_cyc_patch training frames with their labels, next to a real TRAIN frame with an
              object of the same class at the nearest range -> results/rd_step5/diag/examples_{car,cyclist}.png
2. found      on REAL VAL, per model: how many real cars (and cyclists) are found at all, i.e. some detection of ANY
              class with score >= thr has its centre within 4 cells of the object's box centre (Doppler circular),
              and of those, which class the nearest such detection says -> results/rd_step5/diag/found.json
3. where      range and Doppler histograms of the car (and cyclist) label centres, real train vs coherent train
              -> results/rd_step5/diag/where.png

    python scripts/rd_step5_diagnose.py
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
from scripts.rd_train import GPUData, predict  # noqa: E402
from src import rd_step5  # noqa: E402
from src.rd_detector import CenterNetRD  # noqa: E402
from src.rd_synth import RDCache as SynthCache  # noqa: E402
from src.rd_tasks import RDSplit  # noqa: E402
from src.tutorial_plots import rd as rdplot  # noqa: E402

OUT = REPO / "results/rd_step5/diag"
NAMES = ("pedestrian", "cyclist", "car")
COL = {"pedestrian": "#ff4d4d", "cyclist": "#ffd23f", "car": "#ffffff"}
RUN = "unet_lr0.001_e200_s1"
MODELS = {"real-trained (gate, seed 1)": REPO / f"data/rd_gate/runs/{RUN.replace('unet_', 'unet_')}/final.pt",
          "coherent (seed 1)": REPO / f"data/rd_truth/runs/coherent_{RUN}/final.pt",
          "real_car_patch": REPO / f"data/rd_step5/runs/real_car_patch_{RUN}/final.pt",
          "real_cyc_patch": REPO / f"data/rd_step5/runs/real_cyc_patch_{RUN}/final.pt",
          "car_fixed": REPO / f"data/rd_step5/runs/car_fixed_{RUN}/final.pt"}
RADIUS, THRESHOLDS, D = 4.0, (0.1, 0.3), 64


def draw(ax, frame, objs, title, r_res):
    rdplot(ax, frame, title, r_res=r_res, boxes=[o[1:] for o in objs], lo=float(np.percentile(frame, 5)), cbar=False)
    for c, r1, d1, r2, d2 in objs:
        ax.text((d2 - 32 + 0.5) * 0.42, (r2 + 0.5) * r_res, NAMES[c], color=COL[NAMES[c]], fontsize=8,
                va="bottom", ha="right", clip_on=True)


def examples(real):
    real_c = [(np.asarray(o).reshape(-1, 5), i) for i, o in enumerate(real.objects)]
    for name, k in (("real_car_patch", 2), ("real_cyc_patch", 1)):
        s = rd_step5.RDCache(name, "train")
        picks = [i for i, o in enumerate(s.objects) if len(o) and (np.asarray(o)[:, 0] == k).any()]
        picks = picks[len(picks) // 7::len(picks) // 3][:3]
        fig, axs = plt.subplots(3, 2, figsize=(11, 13))
        for row, i in enumerate(picks):
            ob = np.asarray(s.objects[i]).reshape(-1, 5)
            tgt = ob[ob[:, 0] == k][0]
            rc = (tgt[1] + tgt[3]) / 2
            cand = [(abs((o[o[:, 0] == k][0, 1] + o[o[:, 0] == k][0, 3]) / 2 - rc), j) for o, j in real_c
                    if len(o) and (o[:, 0] == k).any()]
            j = min(cand)[1]
            ro = np.asarray(real.objects[j]).reshape(-1, 5)
            rr = (ro[ro[:, 0] == k][0, 1] + ro[ro[:, 0] == k][0, 3]) / 2
            draw(axs[row, 0], s.rd[s.sample_idx[i]], ob, f"{name}: training frame {i}", 50 / 256)
            draw(axs[row, 1], real.rd[real.sample_idx[j]], ro, f"real train: {real.keys[j]}", 50 / 256)
            for ax, c in ((axs[row, 0], rc), (axs[row, 1], rr)):
                ax.set_ylim(max(c * 50 / 256 - 10, 0), min(c * 50 / 256 + 10, 50))
        fig.suptitle(f"{name} (left) vs real train (right): labels drawn, 20 m of range around the "
                     f"{NAMES[k]}", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / f"examples_{NAMES[k]}.png", dpi=90)
        plt.close(fig)


def found(val, dev, cfg):
    gts = [np.asarray(g, float).reshape(-1, 5) for g in val.gts]
    out = {}
    for model, path in MODELS.items():
        if not path.exists():
            out[model] = "checkpoint missing"
            continue
        m = CenterNetRD(3, cfg["model"]["in_frames"], "unet", cfg["model"]["width"]).to(dev)
        m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
        dets = [np.asarray(d, float).reshape(-1, 8) for d in predict(m, val, cfg["eval"]["top_k"])]
        res = {}
        for k in (2, 1):
            for thr in THRESHOLDS:
                n = 0
                called = {c: 0 for c in NAMES}
                for g, d in zip(gts, dets):
                    d = d[d[:, 1] >= thr]
                    for obj in g[g[:, 0] == k]:
                        n += 1
                        if not len(d):
                            continue
                        cr, cd = (obj[1] + obj[3]) / 2, (obj[2] + obj[4]) / 2
                        dd = np.abs(d[:, 3] - cd)
                        dist = np.hypot(d[:, 2] - cr, np.minimum(dd, D - dd))
                        if dist.min() <= RADIUS:
                            called[NAMES[int(d[np.argmin(dist), 0])]] += 1
                f = sum(called.values())
                res[f"{NAMES[k]} @score>={thr}"] = {"real objects": n, "found (any class)": f,
                                                    "found %": round(100 * f / n, 1),
                                                    **{f"called {c}": v for c, v in called.items()}}
        out[model] = res
        print(model, json.dumps(res), flush=True)
    return out


def where(real):
    coh = SynthCache("coherent", "train")
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    stats = {}
    for row, k in enumerate((2, 1)):
        for name, s, col in (("real train", real, "#191919"), ("coherent train", coh, "#257de0")):
            o = np.concatenate([np.asarray(x).reshape(-1, 5) for x in s.objects])
            o = o[o[:, 0] == k]
            r, d = (o[:, 1] + o[:, 3]) / 2, (o[:, 2] + o[:, 4]) / 2
            axs[row, 0].hist(r * 50 / 256, bins=np.arange(0, 51, 1), density=True, histtype="step", lw=2,
                             color=col, label=f"{name} (n={len(o)})")
            axs[row, 1].hist((d - 32) * 0.42, bins=np.arange(-13.5, 13.6, 0.84), density=True, histtype="step",
                             lw=2, color=col, label=name)
            stats[f"{NAMES[k]} | {name}"] = {"n": int(len(o)), "range_m_median": float(np.median(r) * 50 / 256),
                                            "range_m_iqr": [float(np.percentile(r, 25) * 50 / 256),
                                                            float(np.percentile(r, 75) * 50 / 256)],
                                            "abs_velocity_mps_median": float(np.median(np.abs(d - 32)) * 0.42),
                                            "share_approaching": float((d > 32).mean())}
        axs[row, 0].set(xlabel="range (m)", ylabel="density", title=f"{NAMES[k]} labels: range")
        axs[row, 1].set(xlabel="velocity towards the radar (m/s)", title=f"{NAMES[k]} labels: velocity")
        axs[row, 0].legend(frameon=False)
        for ax in axs[row]:
            ax.grid(color="#e6e6e6", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "where.png", dpi=100)
    plt.close(fig)
    return stats


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    real = RDSplit("carrada", "train")
    examples(real)
    stats = where(real)
    print(json.dumps(stats, indent=1))
    cfg = yaml.safe_load((REPO / "configs/rd_gate.yaml").read_text())
    dev = torch.device("cuda")
    out = found(GPUData(RDSplit("carrada", "val"), dev), dev, cfg)
    (OUT / "found.json").write_text(json.dumps({"radius_cells": RADIUS, "found": out, "where": stats}, indent=1))


if __name__ == "__main__":
    main()
