"""Paper pack (docs/notes/journal_batch_prereg.md, item 4): results/paper/ from whatever runs exist. CPU only.

  experiments.csv   one row per truth/fine-tune run: experiment, set, seed, N, primary, per-class AP (centre AP,
                    mean over radii 1/2/4), prereg file, commit that added the result
  figures/figN.{png,pdf} and captions.md (2-line caption + the exact numbers behind each figure)

Map panels: real CARRADA VAL frames only (never train, never test), synthetic panels from each set's own val split,
all on ONE colour scale in dB (the MVRSS input x maps back to dB as lo + x (hi - lo), rd_stats_all.json; synthetic
sets are already standardised to the real input's mean/std, so their values are dB-equivalent). Label boxes drawn.

    python scripts/journal_pack.py
"""
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = REPO / "results/paper"
FIGS = OUT / "figures"
CLASSES = ("pedestrian", "cyclist", "car")
RADII = (1, 2, 4)
VAL_DIRS = ("rd_gate", "rd_truth", "rd_swap", "rd_step5", "rd_step6", "rd_step7", "rd_step8", "rd_gen", "rd_gencurve",
            "rd_gapladder", "rd_det2")
# Okabe-Ito (colour-blind safe), fixed order; text stays black
C = {"a": "#000000", "b": "#0072B2", "c": "#E69F00", "d": "#009E73", "e": "#CC79A7", "R1": "#D55E00",
     "R2": "#56B4E9", "R3": "#F0E442", "R4": "#999999"}
BOX = {0: "#FFFFFF", 1: "#FF6EC7", 2: "#FF3B30"}               # ped, cyc, car (and a text tag: never colour alone)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8,
                     "axes.grid": False, "savefig.dpi": 200, "figure.dpi": 100})
CAPTIONS = {}


# ------------------------------------------------------------------ runs
def _git_added(p):
    r = subprocess.run(["git", "log", "--diff-filter=A", "-1", "--format=%h %ad", "--date=short", "--",
                        str(p.relative_to(REPO))], cwd=REPO, capture_output=True, text=True)
    return tuple(r.stdout.split()) if r.stdout.strip() else ("uncommitted", "")


def _journal_tasks():
    """(set, seed) -> the journal prereg that queued it (batch 1 or batch 2)."""
    from scripts.rd_journal import queue
    out = {}
    b2 = False
    for t in queue():
        b2 = b2 or t[0] in ("curve2", "det2grid", "det2", "a55k") or (t[0] == "truth" and t[1] == "step6")
        f = "journal_batch2_prereg.md" if b2 and t[0] != "recipe" else "journal_batch_prereg.md"
        if t[0] == "truth":
            out[(t[2], int(t[3]))] = f
        elif t[0] == "ladder":
            out[(t[1], int(t[2]))] = f
        elif t[0] == "curve":
            out[(f"ft_{t[1]}_n{t[2]}", int(t[3]))] = f
        elif t[0] == "curve2":
            out[(f"ft_{t[1]}_n{t[2]}_d{t[3]}", int(t[4]))] = f
        elif t[0] == "a55k":
            out[(f"ft_a55k_n{t[1]}", int(t[2]))] = f
        elif t[0] == "det2":
            out[(f"det2:{t[2]}", int(t[3]))] = f
        elif t[0] == "recipe":
            out[(f"ft_{t[1]}_n25", int(t[2]))] = f
            out[(f"recipe_{t[1]}", int(t[2]))] = f
    return out


def _prereg(d, src):
    if d == "rd_gate":
        return "rd_gate_prereg.md"
    if d == "rd_gapladder":
        return "journal_batch_prereg.md"
    if d == "rd_det2":
        return "journal_batch2_prereg.md"
    if src.startswith("ft_a55k") or "_d" in src.rsplit("_n", 1)[-1]:
        return "journal_batch2_prereg.md"
    if d in ("rd_step5", "rd_step6", "rd_step7", "rd_step8"):
        return f"{d}_prereg.md"
    if src.startswith(("swap_", "rev_")):
        return "rd_swap_prereg.md"
    if src.startswith("eng_"):
        return "rd_engine_prereg.md"
    if src.startswith("recipe_") or src.startswith("ft_R"):
        return "rd_recipe_prereg.md"
    if src.startswith(("gen_simscenes", "ft_d")):
        return "rd_gen_simscenes_prereg.md"
    if src.startswith(("transplant_nophys", "ft_f")):
        return "rd_transplant_nophys_prereg.md"
    if src.startswith(("transplant", "ft_e")):
        return "rd_transplant_prereg.md"
    if src == "gen_real_scenes":
        return "rd_gen_real_scenes_prereg.md"
    if src.startswith(("gen_n", "ft_")):
        return "rd_gencurve_prereg.md"
    return "rd_truth_prereg.md"


def class_ap(r):
    return {c: float(np.mean([r[f"centre_ap@{k}/{c}"] for k in RADII])) for c in CLASSES}


def collect():
    """Every val JSON of a run: experiment dir, set, seed, N, primary, per-class AP, prereg, commit."""
    journal, rows = _journal_tasks(), []
    for d in VAL_DIRS:
        for p in sorted((REPO / "results" / d / "val").glob("*.json")):
            r = json.loads(p.read_text())
            if "primary" not in r:
                continue
            stem = p.stem
            if d == "rd_gate":
                if stem == "tmvanet":
                    src, seed = "tmvanet (yardstick)", None
                else:
                    src, seed = "real" if "lr0.001_e200" in stem else f"real_grid_{stem.rsplit('_', 1)[0]}", r.get("seed")
            elif d == "rd_det2":
                src = "det2:" + (r.get("source") or "real")
                seed = r.get("seed")
                if src == "det2:real" and seed == 0:
                    src = f"det2:real_grid_{stem.rsplit('_', 1)[0]}"
            else:
                src, seed = r.get("source") or stem.split("_unet")[0], r.get("seed")
            n = None
            if src.startswith(("ft_", "gen_n", "gen_simscenes_n", "transplant_n")):
                n = int(re.match(r"\d+", src.rsplit("_n", 1)[1]).group())
            elif src.startswith("recipe_"):
                n = 25
            pre = _prereg(d, src)
            jp = journal.get((src, seed))
            if jp and jp not in pre:
                pre += ";" + jp
            rows.append({"experiment": d, "set": src, "seed": seed, "N": n, "primary": r["primary"],
                         **{f"ap_{c}": v for c, v in class_ap(r).items()}, "prereg": pre, **dict(zip(("commit", "commit_date"), _git_added(p))),
                         "file": str(p.relative_to(REPO))})
    return rows


class Runs:
    def __init__(self, rows):
        self.rows = rows
        self.by = defaultdict(dict)
        for r in rows:
            if r["seed"] is not None:
                self.by[r["set"]][int(r["seed"])] = r

    def seeds(self, s, key="primary"):
        """Per-seed values; real = the gate recipe's seeds 1.. (seed 0 was the selection run, left out)."""
        d = self.by.get(s, {})
        return {k: v[key] for k, v in sorted(d.items()) if not (s == "real" and k == 0)}

    def mean(self, s, key="primary"):
        v = list(self.seeds(s, key).values())
        return float(np.mean(v)) if v else float("nan")


# ------------------------------------------------------------------ maps
def norm():
    from src.rd_tasks import carrada_norm
    return carrada_norm()


def to_db(x):
    lo, hi = norm()
    return lo + np.asarray(x, np.float32) * (hi - lo)


def real_val():
    from src.rd_tasks import RDSplit
    v = RDSplit("carrada", "val")
    return {str(k): (to_db(v.rd[i]), np.asarray(o)) for k, i, o in zip(v.keys, v.sample_idx, v.objects)}


def set_val(module, source):
    z = np.load(module.OUT[source] / "val.npz", mmap_mode="r")
    bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
    objs = z["objs"]
    return {str(k): (i, objs[a:b]) for k, i, a, b in zip(z["keys"], z["sample_idx"], bounds[:-1], bounds[1:])}, z


def frame(z, i):
    return to_db(z["rd"][int(i)])


def blobs_on(boxes, seed=0):
    """src/rd_synth.py's blobs recipe (_blob_frame + its set's standardisation) applied to a real VAL frame's boxes."""
    from src import rd_synth as S
    info = json.loads((S.OUT["blobs"] / "info.json").read_text())
    x = S._blob_frame(boxes, np.random.default_rng(seed))
    x = (x - info["source_train_mean"]) / info["source_train_std"] * info["real_train_input_std"] \
        + info["real_train_input_mean"]
    return to_db(x)


VMIN = VMAX = None


def scale():
    """One dB colour scale for every map panel: real val's 1st and 99.9th percentiles."""
    global VMIN, VMAX
    if VMIN is None:
        from src.rd_tasks import RDSplit
        rd = RDSplit("carrada", "val").rd[::8]
        VMIN, VMAX = (float(v) for v in np.percentile(to_db(rd), (1, 99.9)))
    return VMIN, VMAX


def panel(ax, db, boxes, title, sub=None):
    vmin, vmax = scale()
    im = ax.imshow(db, origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest")
    for c, r1, d1, r2, d2 in np.asarray(boxes).reshape(-1, 5):
        ax.add_patch(Rectangle((d1 - .5, r1 - .5), d2 - d1 + 1, r2 - r1 + 1, fill=False, ec=BOX[int(c)], lw=1))
        ax.text(d2 + 1.5, r2, ("ped", "cyc", "car")[int(c)], color=BOX[int(c)], fontsize=6, va="top", clip_on=True)
    ax.set_title(title)
    ax.set_xticks([0, 32, 63])
    ax.set_yticks([0, 128, 255])
    if sub:
        ax.set_xlabel(sub, fontsize=7)
    return im


def colorbar(fig, im, axes):
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("dB (real val 1st-99.9th pct)")


def save(fig, name, caption, numbers):
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    CAPTIONS[name] = (caption, numbers)


def pick(cands, db_of=None):
    """The sample with the most distinct classes, then (if db_of is given) the most visible objects: the summed
    peak-above-frame-median dB inside its boxes; else the most objects. Ties: first in key order."""
    def score(kv):
        b = np.asarray(kv[1]).reshape(-1, 5)
        if db_of is None:
            return len(set(b[:, 0])), len(b)
        db = db_of(kv[0])
        med = float(np.median(db))
        vis = sum(float(db[r1:r2 + 1, d1:d2 + 1].max()) - med for _, r1, d1, r2, d2 in b)
        return len(set(b[:, 0])), vis
    return max(cands, key=score)[0]


# ------------------------------------------------------------------ figures
def realism():
    p = REPO / "results/rd_realism/summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def fig1(runs, rv, rz):
    import scripts.rd_gen_real_scenes as G
    from src import rd_synth as S
    gv, gz = set_val(G, "gen_real_scenes")
    gmap = {"/".join(k.split("/")[2:]): (k, i, o) for k, (i, o) in gv.items()}
    cands = [(k, rv[k][1]) for k in rv if k in gmap and len(rv[k][1])]
    key = pick(cands, lambda k: rv[k][0])
    rdb, rbox = rv[key]
    _, gi, gbox = gmap[key]
    panels = [("real", rdb, rbox, "real val " + key)]
    for s in ("tuned", "coherent"):
        sv, sz = set_val(S, s)
        k = pick([(k, o) for k, (i, o) in list(sv.items())[:400] if len(o)])
        panels.append((s, frame(sz, sv[k][0]), sv[k][1], f"{s} val {k.split('/', 1)[1]}"))
    panels.append(("gen_real_scenes", frame(gz, gi), gbox, "DiT, same val trajectory"))
    panels.append(("blobs", blobs_on(rbox), rbox, "blobs recipe on the same val boxes"))
    real_fid = json.loads((REPO / "results/rd_realism/real_halves.json").read_text())["fid_inception"]
    fid = {k: v["fid_inception"] for k, v in realism().items()}
    fid["real"] = real_fid
    fig, ax = plt.subplots(1, 5, figsize=(10, 3.4), sharey=True, layout="constrained")
    nums = {}
    for a, (s, db, box, where) in zip(ax, panels):
        t = runs.mean(s)
        f = fid.get(s)
        n = len(runs.seeds(s))
        im = panel(a, db, box, s, sub=f"FID {f:.1f}" if f is not None else "FID n/a")
        a.text(0.5, -0.30, f"truth {t:.3f} (n={n})" if n else "truth n/a", transform=a.transAxes, ha="center")
        nums[s] = {"frame": where, "fid_inception": f, "truth_mean": t, "truth_seeds": runs.seeds(s)}
    ax[0].set_ylabel("range cell")
    colorbar(fig, im, ax)
    save(fig, "fig1_teaser",
         "Better-looking maps can train worse. One RD frame per training source (real = real CARRADA val), with Inception "
         "FID to real train and the truth score (real-val centre AP of a detector trained only on that source).\n"
         f"tuned looks closest to real (FID {fid.get('tuned', float('nan')):.0f}) but trains worse "
         f"({runs.mean('tuned'):.3f}) than coherent (FID {fid.get('coherent', float('nan')):.0f}, "
         f"{runs.mean('coherent'):.3f}); the DiT generator is near-real by FID "
         f"({fid.get('gen_real_scenes', float('nan')):.1f}) and still trains at {runs.mean('gen_real_scenes'):.3f}. "
         "Real FID is the real-vs-real split-half reference. All panels share one dB colour scale "
         f"([{VMIN:.1f}, {VMAX:.1f}] dB, real val 1st-99.9th percentile).", nums)
    return key


def fig2(runs):
    rz = realism()
    pts = {s: (v, runs.mean(s), len(runs.seeds(s))) for s, v in rz.items() if s != "real_halves" and runs.seeds(s)}
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    nums = {"sets": {}, "spearman": {}}
    for a, key, lab in zip(ax, ("fid_inception", "fid_radar"), ("Inception FID", "radar-feature FID")):
        x = np.array([v[key] for v, _, _ in pts.values()])
        y = np.array([t for _, t, _ in pts.values()])
        nseed = np.array([n for _, _, n in pts.values()])
        a.scatter(x[nseed >= 3], y[nseed >= 3], s=36, c="#0072B2", ec="white", lw=1, label="3-seed mean", zorder=3)
        a.scatter(x[nseed < 3], y[nseed < 3], s=36, facecolor="white", ec="#0072B2", lw=1.2,
                  label="1-2 seeds", zorder=3)
        for s, xi, yi in zip(pts, x, y):
            if s in ("tuned", "coherent", "blobs", "spec", "gen_real_scenes", "real_scene_patch_all"):
                a.annotate(s, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=6)
        rho, p = spearmanr(x, y)
        nums["spearman"][key] = {"rho": float(rho), "p": float(p), "n_sets": len(x)}
        xy, al = ((0.45, 0.97), ("center", "top")) if key == "fid_inception" else ((0.03, 0.03), ("left", "bottom"))
        a.text(*xy, f"Spearman ρ = {rho:.2f}\n(p = {p:.2g}, n = {len(x)})", transform=a.transAxes,
               ha=al[0], va=al[1])
        a.set_xscale("log")
        a.set_xlabel(f"{lab} to real train (log)")
        a.set_ylabel("truth score (real val primary)")
        a.grid(True, color="#e5e5e5", lw=0.5)
    ax[0].legend(loc="lower left", frameon=False)
    nums["sets"] = {s: {"fid_inception": v["fid_inception"], "fid_radar": v["fid_radar"], "domain_auc": v["domain_auc"],
                        "truth_mean": t, "n_seeds": n} for s, (v, t, n) in sorted(pts.items())}
    nums["real_halves_reference"] = {k: rz["real_halves"][k] for k in ("fid_inception", "fid_radar", "domain_auc")} \
        if "real_halves" in rz else None
    r_i, r_r = nums["spearman"]["fid_inception"], nums["spearman"]["fid_radar"]
    aucs = sorted({round(v["domain_auc"], 3) for v, _, _ in pts.values()})
    save(fig, "fig2_fid_vs_truth",
         f"Realism scores do not predict training value: FID to real train vs truth score for {len(pts)} truth sets "
         f"(Spearman ρ = {r_i['rho']:.2f} Inception, {r_r['rho']:.2f} radar features).\n"
         f"Domain-classifier AUC (real vs synthetic, held-out sequences) is {aucs[0]:.3f}-{aucs[-1]:.3f} across these "
         "sets (real vs real: " + (f"{rz['real_halves']['domain_auc']:.3f}" if 'real_halves' in rz else "n/a")
         + "), so it does not rank them; per-set AUC is listed below.", nums)


def fig3(runs, rv):
    from src import rd_step7
    from src import rd_synth as S
    import src.rd_gapladder as L
    have_bg = (L.OUT["real_bg_patch_all"] / "val.npz").exists()
    s7 = {s: set_val(rd_step7, s) for s in rd_step7.SETS}
    k = pick([(k, o) for k, (i, o) in list(s7["real_scene_patch_all"][0].items())[:400] if len(o)])
    cv, cz = set_val(S, "coherent")
    cols = [("coherent", frame(cz, cv[f"coherent/{k.split('/', 1)[1]}"][0]), cv[f"coherent/{k.split('/', 1)[1]}"][1])]
    for s in ("real_scene_simobj", "real_scene_patch_all"):
        v, z = s7[s]
        kk = f"{s}/{k.split('/', 1)[1]}"
        cols.append((s, frame(z, v[kk][0]), v[kk][1]))
    if have_bg:
        v, z = set_val(L, "real_bg_patch_all")
        kk = f"real_bg_patch_all/{k.split('/', 1)[1]}"
        cols.append(("real_bg_patch_all", frame(z, v[kk][0]), v[kk][1]))
    rk = pick([(kk, o) for kk, (_, o) in rv.items() if len(o)], lambda k: rv[k][0])
    cols.append(("real", *rv[rk]))
    ladder = ["coherent", "real_scene_simobj", "real_bg_simobj", "real_scene_patch_all", "real_bg_patch_all",
              "real_patch_shuffled", "real"]
    fig = plt.figure(figsize=(10, 6), layout="constrained")
    gs = fig.add_gridspec(2, len(cols), height_ratios=(1.3, 1))
    axm = [fig.add_subplot(gs[0, i]) for i in range(len(cols))]
    for a, (s, db, box) in zip(axm, cols):
        im = panel(a, db, box, s)
    axm[0].set_ylabel("range cell")
    colorbar(fig, im, axm)
    ab = fig.add_subplot(gs[1, :])
    nums = {"frame_key": k, "real_frame": rk, "scores": {}}
    xs = [s for s in ladder if runs.seeds(s)]
    for i, s in enumerate(xs):
        v = runs.seeds(s)
        ab.bar(i, np.mean(list(v.values())), width=0.6, color="#0072B2" if s != "real" else "#000000",
               edgecolor="white", linewidth=2)
        ab.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), list(v.values()), s=14, c="white",
                   ec="#333333", lw=0.8, zorder=3)
        ab.text(i, max(max(v.values()), np.mean(list(v.values()))) + 0.015, f"{np.mean(list(v.values())):.3f}\nn={len(v)}", ha="center",
                fontsize=7)
        nums["scores"][s] = {"mean": float(np.mean(list(v.values()))), "seeds": v}
    ab.set_xticks(range(len(xs)), xs, rotation=0, fontsize=7)
    ab.set_ylabel("truth score (real val primary)")
    ab.set_ylim(0, max(0.55, ab.get_ylim()[1]))
    missing = [s for s in ladder if not runs.seeds(s)]
    save(fig, "fig3_gap_ladder",
         "The gap ladder: replacing one simulated factor at a time with real data (top: val frames of one scene, "
         "simulator sets share val sequence " + k.split('/')[1] + "; real = a real val frame). "
         "Bottom: truth score, bar = seed mean, dots = seeds.\n"
         + ("Not yet run: " + ", ".join(missing) + " (journal batch part d). " if missing else "")
         + "Real = gate recipe seeds 1-2 (seed 0, the selection run, left out).", nums)


def fig4():
    z = np.load(REPO / "results/rd_patches/patches.npz")
    summ = json.loads((REPO / "results/rd_patches/summary.json").read_text())
    sets = ("real", "coherent", "tuned")
    fig, ax = plt.subplots(3, 3, figsize=(6.5, 7), sharex=True, sharey=True, layout="constrained")
    nums = {}
    for i, c in enumerate(CLASSES):
        for j, s in enumerate(sets):
            im = ax[i, j].imshow(z[f"{s}|{c}"], origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="auto",
                                 extent=(-10.5, 10.5, -15.5, 15.5))
            m = summ[c][s]
            ax[i, j].set_title(f"{s} · {c}\nn={m['n']} · half-height {m['half_height_range_cells']}×"
                               f"{m['half_height_doppler_cells']}", fontsize=7)
            nums[f"{s}|{c}"] = m
        ax[i, 0].set_ylabel("range offset (cells)")
    for j in range(3):
        ax[2, j].set_xlabel("Doppler offset (cells)")
    cb = fig.colorbar(im, ax=ax, shrink=0.6)
    cb.set_label("(patch - local floor) / (peak - floor)")
    save(fig, "fig4_class_patches",
         "Average object footprint per class, peak-aligned: real CARRADA vs coherent vs tuned "
         "(results/rd_patches; 0 = local floor, 1 = peak).\n"
         "Source: TRAINING samples (scripts/rd_patches.py never reads val); shape-normalised, so this panel uses its "
         "own 0-1 scale rather than the dB scale of the map figures.", nums)


def fig5(runs):
    from src import rd_step6
    v, z = set_val(rd_step6, "real_scene_patch")
    ks = [k for k in list(v)[:600] if len(v[k][1])]
    chosen = []
    for k in sorted(ks, key=lambda k: -len(set(v[k][1][:, 0]))):
        if k.split("/")[1] not in {c.split("/")[1] for c in chosen}:
            chosen.append(k)
        if len(chosen) == 3:
            break
    fig = plt.figure(figsize=(9, 3.6), layout="constrained")
    gs = fig.add_gridspec(1, 5, width_ratios=(1, 1, 1, 0.15, 2.2))
    axm = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for a, k in zip(axm, chosen):
        im = panel(a, frame(z, v[k][0]), v[k][1], "real_scene_patch", sub=k.split("/", 1)[1])
    axm[0].set_ylabel("range cell")
    colorbar(fig, im, axm)
    ab = fig.add_subplot(gs[0, 4])
    sets = [s for s in ("coherent", "real_scene_patch", "real_scene_patch_all") if runs.seeds(s)]
    w = 0.8 / len(sets)
    cols = {"coherent": "#0072B2", "real_scene_patch": "#E69F00", "real_scene_patch_all": "#009E73"}
    nums = {"frames": chosen, "per_class": {}}
    for j, s in enumerate(sets):
        for i, c in enumerate(CLASSES):
            vals = list(runs.seeds(s, f"ap_{c}").values())
            x = i + (j - (len(sets) - 1) / 2) * w
            ab.bar(x, np.mean(vals), width=w, color=cols[s], edgecolor="white", linewidth=2,
                   label=f"{s} (n={len(vals)})" if i == 0 else None)
            ab.scatter(np.full(len(vals), x), vals, s=10, c="white", ec="#333333", lw=0.7, zorder=3)
            nums["per_class"].setdefault(s, {})[c] = {"mean": float(np.mean(vals)), "seeds": vals}
    ab.set_xticks(range(3), CLASSES)
    ab.set_ylabel("centre AP (radii 1/2/4), real val")
    ab.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    cp, cc = nums["per_class"]["coherent"], nums["per_class"].get("real_scene_patch", {})
    save(fig, "fig5_shortcut",
         "The shortcut: pasting real car and cyclist patches into coherent's scenes (real_scene_patch, left) raises "
         "car/cyclist AP but costs pedestrians, whose maps stay simulated.\n"
         + (f"Pedestrian AP {cp['pedestrian']['mean']:.3f} → {cc['pedestrian']['mean']:.3f}, car "
            f"{cp['car']['mean']:.3f} → {cc['car']['mean']:.3f}; pasting all three classes "
            "(real_scene_patch_all) recovers pedestrians." if cc else ""), nums)


def fig6(rv):
    import scripts.rd_gen_real_scenes as G
    gens = {n: set_val(G, f"gen_n{n}") for n in (25, 50, 100, 250)}
    common = None
    for n, (v, _) in gens.items():
        ks = {"/".join(k.split("/")[2:]) for k in v}
        common = ks if common is None else common & ks
    key = pick([(k, rv[k][1]) for k in sorted(common) if k in rv and len(rv[k][1])], lambda k: rv[k][0])
    fig, ax = plt.subplots(1, 5, figsize=(10, 3.3), sharey=True, layout="constrained")
    im = panel(ax[0], *rv[key], "real val", sub=key)
    nums = {"frame": key}
    for a, (n, (v, z)) in zip(ax[1:], gens.items()):
        k = f"gen_n{n}/0/{key}"
        im = panel(a, frame(z, v[k][0]), v[k][1], f"DiT trained on N={n}")
        nums[f"gen_n{n}"] = json.loads((G.OUT[f"gen_n{n}"] / "info.json").read_text())["generator"]
    ax[0].set_ylabel("range cell")
    colorbar(fig, im, ax)
    save(fig, "fig6_generator_vs_n",
         "One real val frame and the DiT generators fine-tuned on N = 25, 50, 100, 250 real sequences, each drawing "
         "the same val trajectory (object positions only; boxes are the real ones).\n"
         "Generator snapshots as chosen by each N's realism sweep (results/rd_gencurve/realism_n*.json).", nums)


def fig7(runs):
    arms = {"a": "a real-N only", "b": "b coherent → real-N", "c": "c DiT(N) → real-N",
            "d": "d DiT(N) on sim scenes → real-N", "e": "e transplant(N) → real-N"}
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    nums = {}
    for arm, lab in arms.items():
        pts = sorted((int(s.rsplit("_n", 1)[1]), runs.seeds(s)) for s in runs.by
                     if s.startswith(f"ft_{arm}_n") and runs.seeds(s))
        if not pts:
            continue
        ns = [n for n, _ in pts]
        means = [np.mean(list(v.values())) for _, v in pts]
        ax.plot(ns, means, "-o", color=C[arm], lw=2, ms=6, mec="white", mew=1.5, label=lab, zorder=3)
        for n, v in pts:
            ax.scatter(np.full(len(v), n) * (1 + 0.02 * (list(arms).index(arm) - 2)), list(v.values()), s=10,
                       facecolor="none", ec=C[arm], lw=0.8, zorder=2)
        nums[arm] = {n: {"mean": float(np.mean(list(v.values()))), "seeds": v} for n, v in pts}
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 250], ["25", "50", "100", "250"])
    ax.minorticks_off()
    ax.set_xlabel("N real training sequences")
    ax.set_ylabel("truth score after real-N fine-tune (real val)")
    ax.grid(True, axis="y", color="#e5e5e5", lw=0.5)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig7_lowdata_curve",
         "Low-data curve: real val score after a 5,000-step real-N fine-tune, by initialisation (line = seed mean, "
         "open dots = seeds).\nSeeds 2-3 of most points are queued (journal batch part b); n per point is listed below.",
         nums)


def fig8(runs):
    order = ["blobs", "spec", "tuned", "coherent", "swap_scenes", "swap_strength", "swap_background", "swap_snr",
             "swap_windows", "swap_labels", "eng_objects", "eng_obj_ped", "eng_obj_cyc", "eng_obj_car",
             "real_bg_simobj", "gen_real_scenes", "real"]
    xs = [s for s in order if runs.seeds(s)]
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    nums = {}
    for i, s in enumerate(xs):
        v = runs.seeds(s)
        m = float(np.mean(list(v.values())))
        ax.plot([i - .3, i + .3], [m, m], color="#000000", lw=2)
        ax.scatter(np.full(len(v), i), list(v.values()), s=18, c="#0072B2", ec="white", lw=1, zorder=3)
        nums[s] = {"mean": m, "seeds": v}
    ax.axhspan(runs.mean("coherent") - 0.044, runs.mean("coherent") + 0.044, color="#eeeeee", zorder=0)
    ax.set_xticks(range(len(xs)), xs, rotation=45, ha="right")
    ax.set_ylabel("truth score (real val primary)")
    save(fig, "fig8_truth_by_source",
         "Truth score per synthetic training source (bar = seed mean, dots = seeds; grey band = coherent mean ± 0.044, "
         "the 'matters' threshold).\nSeeds 2-3 of most sources are queued (journal batch part a).", nums)


def fig9(runs):
    arms = ["b", "R1", "R2", "R3", "R4"]
    fig, ax = plt.subplots(figsize=(5, 3.2), layout="constrained")
    nums = {}
    for i, arm in enumerate(arms):
        pre = runs.seeds("coherent" if arm == "b" else f"recipe_{arm}")
        ft = runs.seeds(f"ft_{arm}_n25")
        for off, v, lab, fc in ((-0.17, pre, "synthetic only", "#56B4E9"), (0.17, ft, "+ real-25 fine-tune", "#0072B2")):
            if not v:
                continue
            ax.bar(i + off, np.mean(list(v.values())), width=0.32, color=fc, edgecolor="white", linewidth=2,
                   label=lab if i == 0 else None)
            ax.scatter(np.full(len(v), i + off), list(v.values()), s=10, c="white", ec="#333333", lw=0.7, zorder=3)
        nums[arm] = {"synthetic_only": pre, "ft_real25": ft}
    b = runs.mean("ft_b_n25")
    ax.axhline(b + 0.044, color="#000000", lw=0.8, ls="--")
    ax.text(len(arms) - 0.5, b + 0.046, "pass line: b + 0.044", ha="right", fontsize=7)
    ax.set_xticks(range(len(arms)), ["b (coherent)", "R1 fit", "R2 wide", "R3 close-slow", "R4 weak cls"])
    ax.set_ylabel("truth score (real val)")
    ax.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_ylim(0, 0.29)
    save(fig, "fig9_recipe",
         "Scene recipe at N = 25: coherent (b) vs four scene recipes, synthetic only and after the real-25 fine-tune "
         "(bar = seed mean, dots = seeds).\nPass rule (rd_recipe_prereg.md): 3-seed fine-tune mean ≥ b's + 0.044; "
         "R1/R2 seeds 2-3 are queued (journal batch part c).", nums)


def captions():
    lines = ["# Paper figures: captions and numbers", "",
             "Generated by scripts/journal_pack.py from the results present at generation time. Truth score = class-mean "
             "centre AP over radii 1/2/4 on real CARRADA val (never test). Map panels: one dB scale for all, real val "
             f"1st-99.9th percentile = [{VMIN:.2f}, {VMAX:.2f}] dB." if VMIN is not None else "", ""]
    for name, (cap, nums) in CAPTIONS.items():
        lines += [f"## {name}", "", cap.replace("\n", "  \n"), "", "```json", json.dumps(nums, indent=1, default=float),
                  "```", ""]
    (OUT / "captions.md").write_text("\n".join(lines))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    with open(OUT / "experiments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"experiments.csv: {len(rows)} runs")
    runs = Runs(rows)
    scale()
    rv = real_val()
    fig1(runs, rv, None)
    fig2(runs)
    fig3(runs, rv)
    fig4()
    fig5(runs)
    fig6(rv)
    fig7(runs)
    fig8(runs)
    fig9(runs)
    captions()
    print("figures:", sorted(p.name for p in FIGS.glob("*")))


if __name__ == "__main__":
    main()
