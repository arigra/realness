"""Footprint realism metric v3 (docs/notes/rd_metric_v3_prereg.md): v2's per-class APPEARANCE terms (signal-region
range extent, Doppler extent, peak SNR, frame change; scripts/rd_metric_v2.py) PLUS per-class SCENE terms (label
range and signed radial velocity). Per class: the worst term -> a predicted class score 1 / worst; v3 = the mean
over the 3 classes (like the truth score's class mean). Higher v3 = more real = predicted higher AP. CPU only;
training samples only; never val or test; nothing is fitted.

  scene terms, per labelled object of frame t (training samples): range = box-centre row (cells), radial velocity =
  (box-centre Doppler - 32) * 0.42 m/s (positive = towards the radar), on the RD-task labels of the set.
  every term: d(S, c, p) = W1(S_cp, Real_cp) / W1(A_cp, B_cp), real halves by sequence as v1/v2.

    python scripts/rd_metric_v3.py values   -> results/rd_metric/footprints_v3_values.npz (appearance from v2's file,
                                               computed for sets it lacks; scene values for all)
    python scripts/rd_metric_v3.py score    -> results/rd_metric/footprint_v3.json, footprint_v3_vs_truth.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr, wasserstein_distance as W1

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_footprints import CLASSES, SETS as SETS_V2, load as load_v2  # noqa: E402
from scripts.rd_metric_v2 import PROPS as APPEARANCE, footprints as appearance_values  # noqa: E402
from src import rd_step5  # noqa: E402

OUT = REPO / "results" / "rd_metric"
V2 = OUT / "footprints_v2_values.npz"
VALUES = OUT / "footprints_v3_values.npz"
SCENE = ("range", "radial_velocity")
SETS = list(SETS_V2) + list(rd_step5.SETS)
RUN = "_unet_lr0.001_e200_s{}"
FAMILIES = {"reference": lambda s: s in ("coherent", "tuned", "spec", "blobs"),
            "one-way": lambda s: s.startswith("swap_"), "reverse": lambda s: s.startswith("rev_"),
            "engine": lambda s: s.startswith("eng_"), "step5": lambda s: s in rd_step5.SETS}
OTHER = {"fid_inception": lambda r: r["fid_inception"], "kid_inception": lambda r: r["kid_inception"][0],
         "fid_radar": lambda r: r["fid_radar"], "domain_auc": lambda r: r["domain_classifier"]["auc"]}
STYLE = {"reference": ("#257de0", "o"), "one-way": ("#f47230", "s"), "reverse": ("#00b894", "^"),
         "engine": ("#f2a600", "D"), "step5": ("#a05cd6", "P")}


def load(name):
    return rd_step5.RDCache(name, "train") if name in rd_step5.SETS else load_v2(name)


def family(s):
    return next(f for f, sel in FAMILIES.items() if sel(s))


def scene_values(split, mask=None):
    keep = np.arange(len(split.objects)) if mask is None else np.nonzero(mask)[0]
    o = [np.asarray(split.objects[i]).reshape(-1, 5) for i in keep]
    o = np.concatenate(o) if o else np.zeros((0, 5))
    out = {}
    for k, c in enumerate(CLASSES):
        x = o[o[:, 0] == k]
        out[c] = {"range": (x[:, 1] + x[:, 3]) / 2, "radial_velocity": ((x[:, 2] + x[:, 4]) / 2 - 32) * 0.42}
    return out


def values():
    v2 = dict(np.load(V2))
    vals = dict(np.load(VALUES)) if VALUES.exists() else {}
    names = ["real", "real_half_A", "real_half_B"] + SETS
    real = load("real")
    seq = np.array([str(k).split("/")[0] for k in real.keys])
    a_mask = np.isin(seq, sorted(set(seq))[0::2])
    masks = {"real": None, "real_half_A": a_mask, "real_half_B": ~a_mask}
    for n in names:
        if f"{n}|car|range" in vals:
            continue
        split = real if n in masks else load(n)
        m = masks.get(n)
        app = ({c: {p: v2[f"{n}|{c}|{p}"] for p in APPEARANCE} for c in CLASSES} if f"{n}|car|peak_snr" in v2
               else appearance_values(split, m))
        sc = scene_values(split, m)
        for c in CLASSES:
            for p in APPEARANCE:
                vals[f"{n}|{c}|{p}"] = app[c][p]
            for p in SCENE:
                vals[f"{n}|{c}|{p}"] = sc[c][p]
        np.savez_compressed(VALUES, **vals)
        print(n, {c: {"range_med": round(float(np.median(sc[c]["range"])), 1),
                      "v_med": round(float(np.median(sc[c]["radial_velocity"])), 2)} for c in CLASSES}, flush=True)


def footprint_v3(v, name):
    d = {c: {p: float(W1(v[f"{name}|{c}|{p}"], v[f"real|{c}|{p}"])
                      / W1(v[f"real_half_A|{c}|{p}"], v[f"real_half_B|{c}|{p}"]))
             for p in APPEARANCE + SCENE if len(v[f"{name}|{c}|{p}"])} for c in CLASSES}
    worst = {c: max(dc.values()) for c, dc in d.items()}
    pred = {c: 1.0 / worst[c] for c in CLASSES}
    return {"v3": float(np.mean(list(pred.values()))), "predicted_class_score": pred, "worst": worst,
            "worst_term": {c: max(dc, key=dc.get) for c, dc in d.items()},
            "appearance_worst": {c: max(d[c][p] for p in APPEARANCE) for c in CLASSES},
            "scene_worst": {c: max(d[c][p] for p in SCENE) for c in CLASSES}, "components": d}


def truth(s, seed):
    for dd in ("rd_truth", "rd_swap", "rd_step5"):
        p = REPO / "results" / dd / "val" / f"{s}{RUN.format(seed)}.json"
        if p.exists():
            r = json.loads(p.read_text())
            return r["primary"], {c: float(np.mean([r[f"centre_ap@{q}/{c}"] for q in (1, 2, 4)])) for c in CLASSES}
    return None, None


def rho(x, y):
    r = spearmanr(x, y)
    return {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 4), "n": len(x)}


def score():
    v = dict(np.load(VALUES))
    fp = {s: footprint_v3(v, s) for s in SETS + ["real_half_B"] if f"{s}|car|range" in v}
    rows = {}
    for s in SETS:
        prim, per = truth(s, 1)
        if prim is None or s not in fp:
            continue
        r = {"family": family(s), "truth_primary": prim, **{f"truth_{c}": per[c] for c in CLASSES},
             "v3": fp[s]["v3"], **{f"pred_{c}": fp[s]["predicted_class_score"][c] for c in CLASSES},
             **{f"appearance_worst_{c}": fp[s]["appearance_worst"][c] for c in CLASSES},
             **{f"scene_worst_{c}": fp[s]["scene_worst"][c] for c in CLASSES}}
        rp = REPO / "results" / "rd_realism" / f"{s}.json"
        if rp.exists():
            r.update({k: f(json.loads(rp.read_text())) for k, f in OTHER.items()})
        rows[s] = r
    common = [s for s in rows if all(k in rows[s] for k in OTHER)]
    groups = {"all": lambda s: True, **{f"without {f}": (lambda f: lambda s: family(s) != f)(f) for f in FAMILIES}}
    sp = {}
    for label, pool in ((f"all sets with truth (n={len(rows)})", list(rows)),
                        (f"sets with FID too (n={len(common)})", common)):
        sp[label] = {}
        for g, sel in groups.items():
            ss = [s for s in pool if sel(s)]
            if len(ss) < 4:
                continue
            block = {"v3 vs primary": rho([rows[s]["v3"] for s in ss], [rows[s]["truth_primary"] for s in ss])}
            for c in CLASSES:
                block[f"pred_{c} vs {c} AP"] = rho([rows[s][f"pred_{c}"] for s in ss],
                                                    [rows[s][f"truth_{c}"] for s in ss])
            if pool is common:
                for k in OTHER:
                    block[f"{k} vs primary"] = rho([rows[s][k] for s in ss], [rows[s]["truth_primary"] for s in ss])
            sp[label][g] = block
    out = {"floor_real_half_B": fp["real_half_B"], "sets": rows, "components": fp, "spearman": sp}
    (OUT / "footprint_v3.json").write_text(json.dumps(out, indent=1))

    f = fp["real_half_B"]
    print(f"floor (real half B): v3 {f['v3']:.3f}  " + "  ".join(f"{c} {f['predicted_class_score'][c]:.2f}" for c in CLASSES))
    print(f"{'set':20s} {'family':9s} primary  v3     " + "  ".join(f"{c[:3]}AP pred worst-term     " for c in CLASSES))
    for s, r in sorted(rows.items(), key=lambda kv: -kv[1]["truth_primary"]):
        print(f"{s:20s} {r['family']:9s} {r['truth_primary']:.4f}  {r['v3']:.3f}  " + "  ".join(
            f"{r[f'truth_{c}']:.3f} {r[f'pred_{c}']:.2f} {fp[s]['worst_term'][c]:15s}" for c in CLASSES))
    for label, blocks in sp.items():
        print(f"\nSpearman rho (p), {label}  (v3 and pred_*: positive = predicts; FID/KID/AUC: negative = predicts)")
        for g, b in blocks.items():
            print(f"  {g:18s} n={b['v3 vs primary']['n']:2d}  " + "  ".join(f"{k} {x['rho']:+.2f} ({x['p']:.3f})"
                                                                          for k, x in b.items()))

    panels = [("v3", "truth_primary"), *[(f"pred_{c}", f"truth_{c}") for c in CLASSES], ("fid_inception", "truth_primary")]
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.4))
    for ax, (k, t) in zip(axs, panels):
        ss = [s for s in rows if k in rows[s]]
        for fam, (col, mk) in STYLE.items():
            fs = [s for s in ss if rows[s]["family"] == fam]
            ax.scatter([rows[s][k] for s in fs], [rows[s][t] for s in fs], s=46, c=col, marker=mk,
                       edgecolors="white", linewidths=1.0, label=fam, zorder=3)
        r = rho([rows[s][k] for s in ss], [rows[s][t] for s in ss])
        ax.set_title(f"{k} vs {t}\nrho {r['rho']:+.2f} (p {r['p']:.2f}, n {r['n']})", fontsize=10, color="#191919")
        ax.set_xlabel(k + ("  (higher = less real)" if k == "fid_inception" else "  (higher = more real)"),
                      fontsize=9, color="#666666")
        ax.set_ylabel(t, fontsize=9, color="#666666")
        ax.grid(color="#e6e6e6", linewidth=0.6, zorder=0)
        for spn in ("top", "right"):
            ax.spines[spn].set_visible(False)
    axs[0].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("Footprint v3 (appearance + scene, worst term per class) vs truth, next to FID", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "footprint_v3_vs_truth.png", dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("values", "score"))
    values() if ap.parse_args().stage == "values" else score()
