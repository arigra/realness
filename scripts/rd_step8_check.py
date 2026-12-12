"""Checks of the step-8 set real_bg_simobj on the first N train sequences, before any run (no training, no scores).

1. same objects and labels as step 7's real_scene_simobj set;
2. cells far from every object equal the real background;
3. peak of each labelled object above its local floor (median of the 31 x 21 cells around it), per class: this set,
   step 7's set as the detector sees it (real units), and real train;
4. a figure: real frames with objects, this set, step 7's set -> results/rd_step8/check.png

    python scripts/rd_step8_check.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import rd_step7 as S7, rd_step8 as S8  # noqa: E402
from src.rd_synth import SEED0, SEQ_LEN, _objects  # noqa: E402
from src.rd_tasks import N_FRAMES, RDSplit, carrada_norm  # noqa: E402

N, NAMES, OUT = 150, ("pedestrian", "cyclist", "car"), REPO / "results/rd_step8"


def excess(x, boxes):
    out = []
    for c, r1, d1, r2, d2 in boxes:
        r, d = (r1 + r2) // 2, (d1 + d2) // 2
        p = x[max(0, r - 15):r + 16][:, np.arange(d - 10, d + 11) % 64]
        out.append((c, x[r1:r2 + 1, d1:d2 + 1].max() - np.median(p)))
    return out


def main():
    lo, hi = carrada_norm()
    s7 = S7.RDCache("real_scene_simobj", "train")
    real = RDSplit("carrada", "train")
    rd, _ = S8.backgrounds()
    same, far, ex, shown, k = True, 0.0, {"real_bg_simobj": [], "real_scene_simobj": [], "real train": []}, [], 0
    for i in range(N):
        o = S8.step8_sequence(SEED0["train"] + i)
        bg = rd[o["meta"]["background"][1]:][:SEQ_LEN]
        k_, c_ = S8.scale()
        x, bg = ((v * k_ + c_) * (hi - lo) + lo for v in (o["x"].numpy(), bg))     # as the detector sees it, real dB
        for t in range(N_FRAMES - 1, SEQ_LEN):
            b = _objects(o["labels"][t])
            same &= np.array_equal(b, s7.objects[k])
            ex["real_bg_simobj"] += excess(x[t], b)
            ex["real_scene_simobj"] += excess(s7.rd[s7.sample_idx[k]] * (hi - lo) + lo, b)
            if not len(o["classes"]):
                far = max(far, float(np.abs(x[t] - bg[t]).max()))
            if t == 8 and len(b):
                shown.append((x[t], b, s7.rd[s7.sample_idx[k]] * (hi - lo) + lo))
            k += 1
    for i in range(0, len(real), 5):
        ex["real train"] += excess(real.rd[real.sample_idx[i]] * (hi - lo) + lo, real.objects[i])
    stats = {"same_labels_as_step7": bool(same), "max_change_without_objects_db": far,
             "object_peak_over_local_floor_db (p10, median, p90)": {
                 s: {c: np.round(np.percentile([v for q, v in e if q == j], (10, 50, 90)), 1).tolist()
                     for j, c in enumerate(NAMES)} for s, e in ex.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    shown = [shown[j] for j in np.linspace(0, len(shown) - 1, 5).astype(int)]
    withobj = [i for i in range(len(real)) if len(real.objects[i])]
    pick = [withobj[j] for j in np.linspace(0, len(withobj) - 1, 5).astype(int)]
    rows = [("real train", [(real.rd[real.sample_idx[i]] * (hi - lo) + lo, real.objects[i]) for i in pick]),
            ("real_bg_simobj", [(a, b) for a, b, _ in shown]), ("real_scene_simobj (step 7)", [(c, b) for _, b, c in shown])]
    fig, ax = plt.subplots(3, 5, figsize=(13, 12), layout="constrained")
    for a, (name, ms) in zip(ax, rows):
        for q, (m, b) in zip(a, ms):
            im = q.imshow(m, origin="lower", aspect="auto", vmin=52, vmax=95, cmap="viridis")
            for c, r1, d1, r2, d2 in b:
                q.add_patch(plt.Rectangle((d1 - .5, r1 - .5), d2 - d1 + 1, r2 - r1 + 1, fill=False, ec="w"))
                q.text(d2 + 1, r2, NAMES[c], color="w", fontsize=7, clip_on=True)
            q.set_title(name, fontsize=9)
    fig.supxlabel("Doppler bin")
    fig.supylabel("range bin")
    fig.colorbar(im, ax=ax, label="dB", shrink=0.5)
    fig.savefig(OUT / "check.png", dpi=80)


if __name__ == "__main__":
    main()
