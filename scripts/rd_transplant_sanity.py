"""Sanity check of transplant_n25 / transplant_n100 (CPU only; no training): label placement, object peak level and
width vs real train objects at the same range, track reuse, and the level of the pasted window vs its surroundings.

    python scripts/rd_transplant_sanity.py   -> results/rd_transplant/sanity.json, results/rd_transplant/sanity_n<N>.png
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_transplant as TP  # noqa: E402
from src.rd_step5 import HD, HR  # noqa: E402
from src.rd_tasks import N_FRAMES, carrada_boxes  # noqa: E402

BINS = (0, 10, 20, 30, 50)                              # range bands, m
CLS = ("pedestrian", "cyclist", "car")


def snr(f, b):
    """Box peak minus the median of the ring (box grown by 10, minus box grown by 2), dB; range clipped, Doppler circular."""
    _, r1, d1, r2, d2 = b
    rows = np.arange(max(r1 - 10, 0), min(r2 + 10, TP.R - 1) + 1)
    cols = np.arange(d1 - 10, d2 + 11)
    ring = f[np.ix_(rows, cols % TP.D)]
    inner = ((rows[:, None] >= r1 - 2) & (rows[:, None] <= r2 + 2) & (cols[None, :] >= d1 - 2) & (cols[None, :] <= d2 + 2))
    return float(f[r1:r2 + 1, d1:d2 + 1].max() - np.median(ring[~inner]))


def stats(rows):
    out = {}
    for c in range(3):
        for a, b in zip(BINS[:-1], BINS[1:]):
            x = np.array([r[1:] for r in rows if r[0] == c and a <= r[1] < b]).reshape(-1, 4)
            if len(x):
                out[f"{CLS[c]} {a}-{b} m"] = {"n": len(x), "snr_med": round(float(np.median(x[:, 1])), 1),
                                              "range_ext_med": float(np.median(x[:, 2])),
                                              "dopp_ext_med": float(np.median(x[:, 3]))}
    return out


def real_rows():
    """All real CARRADA train windows (radSeq data/carrada_seq, true dB), frame t = 7: per object (cls, range m, snr, extents)."""
    d = TP.RADSEQ / "data/carrada_seq"
    x = np.load(d / "train_x.npy", mmap_mode="r")
    meta = torch.load(d / "train_labels.pt", weights_only=False)["meta"]
    rows = []
    for i, m in enumerate(meta):
        b = carrada_boxes(m["recording"]).get(m["samples"][7])
        if b is None:
            continue
        f = np.asarray(x[i, 7])
        for o in np.asarray(b).reshape(-1, 5):
            rows.append((int(o[0]), (o[1] + o[3]) / 2 * TP.R_M, snr(f, o), o[3] - o[1] + 1, o[4] - o[2] + 1))
    return rows


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = {"real_train_all": stats(real_rows())}
    for n in (25, 100):
        src = f"transplant_n{n}"
        info = json.loads((TP.OUT[src] / "info.json").read_text())
        z = np.load(TP.OUT[src] / "train.npz")
        to_db = lambda a: (a - info["real_train_input_mean"]) / info["real_train_input_std"] * info["source_train_std"] \
            + info["source_train_mean"]                                                   # back to dB
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        rd = z["rd"]
        # (a) labels on objects: the argmax of the 31 x 21 window around the box centre (zero-Doppler stripe
        # columns 31-33 excluded unless inside the box) lies in the box (+-1 cell)
        withobj = [i for i in range(len(z["n_obj"])) if z["n_obj"][i]]
        rng = np.random.default_rng(0)
        pick = sorted(rng.choice(withobj, 20, replace=False))
        on, rows, ring_vs_out = 0, [], []
        for i in pick:
            f = to_db(rd[z["sample_idx"][i]])
            for o in z["objs"][bounds[i]:bounds[i + 1]]:
                _, r1, d1, r2, d2 = o
                rc, dc = (r1 + r2) // 2, (d1 + d2) // 2
                rr = np.arange(max(rc - HR, 0), min(rc + HR, TP.R - 1) + 1)
                cc = np.arange(dc - HD, dc + HD + 1) % TP.D
                w = f[np.ix_(rr, cc)].copy()
                stat = np.minimum(np.abs(cc - 32), TP.D - np.abs(cc - 32)) <= 1     # zero-Doppler stripe, unless boxed
                w[:, stat & ~((cc >= d1) & (cc <= d2))] = -np.inf
                pr, pc = np.unravel_index(np.argmax(w), w.shape)
                on += int(r1 - 1 <= rr[pr] <= r2 + 1 and (cc[pc] - d1 + 1) % TP.D <= (d2 - d1 + 2))
        tot20 = int(sum(z["n_obj"][i] for i in pick))
        # (b) peak level and width vs real at the same range, on all train objects (first 3,000 samples)
        for i in range(min(3000, len(z["n_obj"]))):
            if not z["n_obj"][i]:
                continue
            f = to_db(rd[z["sample_idx"][i]])
            for o in z["objs"][bounds[i]:bounds[i + 1]]:
                rows.append((int(o[0]), (o[1] + o[3]) / 2 * TP.R_M, snr(f, o), o[3] - o[1] + 1, o[4] - o[2] + 1))
                # (d) window texture: median of the pasted window outside the box (grown by 2) minus median just outside
                _, r1, d1, r2, d2 = o
                rc, dc = (r1 + r2) // 2, (d1 + d2) // 2
                big = f[max(rc - HR - 8, 0):rc + HR + 9][:, np.arange(dc - HD - 8, dc + HD + 9) % TP.D]
                rr = np.arange(max(rc - HR - 8, 0), min(rc + HR + 8, TP.R - 1) + 1)[:, None]
                cc = np.arange(dc - HD - 8, dc + HD + 9)[None, :]
                inwin = (np.abs(rr - rc) <= HR - 4) & (np.abs(cc - dc) <= HD - 4)
                inbox = (rr >= r1 - 2) & (rr <= r2 + 2) & (cc >= d1 - 2) & (cc <= d2 + 2)
                outwin = (np.abs(rr - rc) > HR) | (np.abs(cc - dc) > HD)
                static = np.minimum(np.abs(cc % TP.D - 32), TP.D - np.abs(cc % TP.D - 32)) <= 2
                a, b = big[inwin & ~inbox & ~static], big[outwin & ~static]
                if a.size and b.size:
                    ring_vs_out.append(float(np.median(a) - np.median(b)))
        # (c) track reuse: re-run the deterministic compose and record which bank track each placed object used
        x_real, boxes = TP.real_n(n)
        tracks, _ = TP.bank(x_real, boxes)
        comps, rv = TP.situations(boxes)
        used = Counter()
        orig = TP.place

        def place(stack, tr, dr, dd, xr, wt):
            res = orig(stack, tr, dr, dd, xr, wt)
            if res[1] >= TP.VISIBLE_DB:
                used[id(tr)] += 1
            return res
        TP.place = place
        bg = TP.backgrounds("train")
        _, objs2, st = TP.compose(len(z["n_obj"]), bg, tracks, comps, rv, x_real, 7000 + n)
        TP.place = orig
        same = all(np.array_equal(a, z["objs"][bounds[k]:bounds[k + 1]]) for k, a in enumerate(objs2))
        counts = sorted(used.values(), reverse=True)
        by_cls = Counter(t["cls"] for t in tracks if id(t) in used)
        out[src] = {"labels_on_object_20_samples": f"{on}/{tot20}", "objects_by_range_class": stats(rows),
                    "window_minus_outside_db": {"median": round(float(np.median(ring_vs_out)), 2),
                                                "q25": round(float(np.percentile(ring_vs_out, 25)), 2),
                                                "q75": round(float(np.percentile(ring_vs_out, 75)), 2)},
                    "tracks_in_bank": len(tracks), "tracks_used": len(used),
                    "tracks_used_by_class": [by_cls[c] for c in range(3)], "placements": int(sum(counts)),
                    "uses_per_track": {"max": counts[0], "median": float(np.median(counts)), "min": counts[-1]},
                    "top5_share": round(sum(counts[:5]) / sum(counts), 3), "recompose_identical_labels": bool(same)}
        print(src, json.dumps({k: v for k, v in out[src].items() if k != "objects_by_range_class"}), flush=True)
        # picture: 6 transplanted samples with labels
        fig, ax = plt.subplots(1, 6, figsize=(18, 5), layout="constrained")
        for a, i in zip(ax, pick[:6]):
            f = to_db(rd[z["sample_idx"][i]])
            a.imshow(f, origin="lower", aspect="auto", vmin=np.percentile(f, 5), vmax=np.percentile(f, 99.8))
            for c, r1, d1, r2, d2 in z["objs"][bounds[i]:bounds[i + 1]]:
                a.add_patch(plt.Rectangle((d1 - .5, r1 - .5), d2 - d1 + 1, r2 - r1 + 1, fill=False, ec="w"))
                a.add_patch(plt.Rectangle(((d1 + d2) / 2 - HD - .5, (r1 + r2) / 2 - HR - .5), 2 * HD + 1, 2 * HR + 1,
                                          fill=False, ec="r", ls=":"))
            a.set_title(f"{src} sample {i}", fontsize=9)
        fig.suptitle("white = label, red dotted = approx. pasted 31 x 21 window; dB")
        fig.savefig(REPO / f"results/rd_transplant/sanity_n{n}.png", dpi=60)
    (REPO / "results/rd_transplant/sanity.json").write_text(json.dumps(out, indent=1))
    for k in ("real_train_all", "transplant_n25", "transplant_n100"):
        s = out[k] if k == "real_train_all" else out[k]["objects_by_range_class"]
        print(k, {kk: (v["n"], v["snr_med"], v["range_ext_med"], v["dopp_ext_med"]) for kk, v in s.items()})


if __name__ == "__main__":
    main()
