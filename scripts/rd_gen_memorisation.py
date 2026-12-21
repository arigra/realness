"""Memorisation check of gen_real_scenes (radSeq's carrada_ft_p16, epoch 32, EMA, 100 steps). CPU only, no training.

Each generated training sample was drawn for the object list of one real CARRADA train frame (its "source"). For N
random generated samples with at least one object, the Pearson correlation (scale-free, so map units do not matter):
  own        generated vs its own source real frame
  (a) real   the source real frame vs the real frames 1 and 3 later in the same recording (real data vs itself)
  (b) other  generated vs the real train frame from ANOTHER recording whose objects are most alike
             (same classes, nearest box centres)
  repeat     generated vs the other draw for the same object list (the set has 2 per list)
each on the whole map and on the object region only (the source frame's boxes, padded by 2 cells).

Verdict rule, fixed before computing (Ari): copying if generated samples are much closer to their own source maps
than real frames are to their neighbours. "Much" made concrete now: median own correlation above the median real
next-frame correlation by more than 0.10, on the object region (what a detector learns from).
-> results/rd_gen/memorisation.json, results/rd_gen/memorisation.png

    CUDA_VISIBLE_DEVICES= python scripts/rd_gen_memorisation.py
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
from scripts.rd_gen_real_scenes import RDCache  # noqa: E402
from src.rd_tasks import RDSplit, carrada_sequences  # noqa: E402

N, PAD, MARGIN, SEED = 300, 2, 0.10, 0
OUT = REPO / "results/rd_gen"


def corr(a, b, mask=None):
    a, b = (a, b) if mask is None else (a[mask], b[mask])
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def region(boxes):
    m = np.zeros((256, 64), bool)
    for _, r1, d1, r2, d2 in boxes:
        m[max(0, r1 - PAD):r2 + PAD + 1, max(0, d1 - PAD):d2 + PAD + 1] = True
    return m


def main():
    gen, real = RDCache("gen_real_scenes", "train"), RDSplit("carrada", "train")
    index, start = {}, 0                               # (recording, frame) -> real rd index (all frames)
    for seq, frames in carrada_sequences("train"):
        index.update({(seq, int(f)): start + j for j, f in enumerate(frames)})
        start += len(frames)
    assert start == len(real.rd)
    assert all(index[(str(k).split("/")[0], int(str(k).split("/")[1]))] == t for k, t in zip(real.keys, real.sample_idx))
    lab = {(str(k).split("/")[0], int(str(k).split("/")[1])): o for k, o in zip(real.keys, real.objects)}
    pool = [(key, o) for key, o in lab.items() if len(o)]
    rng = np.random.default_rng(SEED)
    cand = [i for i in range(len(gen.keys)) if len(gen.objects[i])]
    pick = rng.choice(cand, N, replace=False)
    by_key = {k: i for i, k in enumerate(gen.keys)}
    rows, examples = [], []
    for i in pick:
        r, seq, f = gen.keys[i].split("/")[1:]
        f = int(f)
        g, src = gen.rd[gen.sample_idx[i]], real.rd[index[(seq, f)]]
        boxes = gen.objects[i]
        m = region(boxes)
        row = {"own": (corr(g, src), corr(g, src, m))}
        for k in (1, 3):
            if (seq, f + k) in index:
                nxt = real.rd[index[(seq, f + k)]]
                row[f"real_next{k}"] = (corr(src, nxt), corr(src, nxt, m))
        cls = sorted(boxes[:, 0].tolist())
        cen = np.c_[(boxes[:, 1] + boxes[:, 3]) / 2, (boxes[:, 2] + boxes[:, 4]) / 2][np.argsort(boxes[:, 0], kind="stable")]
        best, bd = None, np.inf
        for (s2, f2), o in pool:
            if s2 == seq or sorted(o[:, 0].tolist()) != cls:
                continue
            c2 = np.c_[(o[:, 1] + o[:, 3]) / 2, (o[:, 2] + o[:, 4]) / 2][np.argsort(o[:, 0], kind="stable")]
            d = np.abs(c2 - cen).sum()
            if d < bd:
                best, bd = (s2, f2), d
        if best is not None:
            other = real.rd[index[best]]
            row["other_similar"] = (corr(g, other), corr(g, other, m))
            row["other_centre_distance_cells"] = float(bd)
        twin = by_key.get(f"gen_real_scenes/{1 - int(r)}/{seq}/{f:06d}")
        if twin is not None:
            row["repeat"] = (corr(g, gen.rd[gen.sample_idx[twin]]), corr(g, gen.rd[gen.sample_idx[twin]], m))
        rows.append(row)
        if len(examples) < 6 and i % 2 == 0:
            examples.append((g, src, boxes, f"{seq} {f:06d}", row["own"][1]))
    names = ("own", "real_next1", "real_next3", "other_similar", "repeat")
    res = {"n": N, "region_pad_cells": PAD, "rule": f"copying if median own (object region) > median real_next1 "
           f"(object region) + {MARGIN}",
           "median_correlation": {n: {"whole_map": round(float(np.median([r[n][0] for r in rows if n in r])), 3),
                                      "object_region": round(float(np.median([r[n][1] for r in rows if n in r])), 3),
                                      "pairs": sum(n in r for r in rows)} for n in names},
           "median_other_centre_distance_cells": float(np.median([r["other_centre_distance_cells"] for r in rows
                                                                  if "other_centre_distance_cells" in r]))}
    mc = res["median_correlation"]
    res["share_own_above_real_next1_object_region"] = round(float(np.mean(
        [r["own"][1] > r["real_next1"][1] for r in rows if "real_next1" in r])), 3)
    res["copying"] = mc["own"]["object_region"] > mc["real_next1"]["object_region"] + MARGIN
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "memorisation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    fig, ax = plt.subplots(2, 6, figsize=(16, 9), layout="constrained")
    for j, (g, src, boxes, name, c) in enumerate(examples):
        for q, x, t in ((ax[0, j], g, f"generated\n{name}"), (ax[1, j], src, f"its source real frame\nobject corr {c:.2f}")):
            im = q.imshow(x, origin="lower", aspect="auto", vmin=0.18, vmax=0.5)
            for k, r1, d1, r2, d2 in boxes:
                q.add_patch(plt.Rectangle((d1 - .5, r1 - .5), d2 - d1 + 1, r2 - r1 + 1, fill=False, ec="w"))
                q.text(d2 + 1, r2, ("ped", "cyc", "car")[k], color="w", fontsize=8, clip_on=True)
            q.set_title(t, fontsize=8)
    fig.supxlabel("Doppler bin")
    fig.supylabel("range bin")
    fig.colorbar(im, ax=ax, label="detector input (normalised)", shrink=0.5)
    fig.savefig(OUT / "memorisation.png", dpi=70)


if __name__ == "__main__":
    main()
