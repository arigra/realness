"""Phase 0 checks on the finished runs (real CARRADA val only; the test split is never loaded).

  infer    (GPU) each final checkpoint's detections, decoded here and not by src/rd_detector.decode
  analyse  (CPU) rescoring with the audit's independent metric (audit/scripts/audit_metric.py); Welch 95% intervals and
           Holm within the families F1-F3 registered in docs/notes/supervision_ablation_prereg.md; the low-data
           families; the registered pedestrian -> cyclist confusion; recording-level bootstrap and leave-one-out

    python scripts/rd_phase0_analysis.py infer
    python scripts/rd_phase0_analysis.py analyse      # -> results/phase0/phase0.json, docs/notes/phase0_results.md
"""
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "audit/scripts"))
DETS, OUT = REPO / "data/rd_phase0/dets", REPO / "results/phase0"
CL = ("pedestrian", "cyclist", "car")
R3 = "_unet_lr0.001_e200_s[123].json"
PATTERNS = ["rd_gate/val/unet_lr0.001_e200_s[123].json"] + [f"{d}/val/{s}{R3}" for d, s in (
    ("rd_truth", "coherent"), ("rd_truth", "tuned"), ("rd_step7", "real_scene_simobj"),
    ("rd_step7", "real_scene_patch_all"), ("rd_step6", "real_scene_patch"), ("rd_step8", "real_bg_simobj"),
    ("rd_gapladder", "real_bg_patch_all"), ("rd_gapladder", "real_patch_shuffled"), ("rd_ablation", "abl_E1"),
    ("rd_ablation", "abl_E2"), ("rd_ablation", "abl_patch_simboxes"), ("rd_swap", "eng_obj_ped"),
    ("rd_swap", "eng_objects"), ("rd_gen", "gen_real_scenes"))] + [
    "rd_gencurve/val/ft_[abc]_n*_e20_s[123].json", "rd_gencurve/val/ft_a55k_n*_s[123].json", "rd_det2/val/*.json"]
SHORT = {"real_scene_simobj": "simobj", "real_scene_patch_all": "patch_all", "real_scene_patch": "patch",
         "real_bg_simobj": "bg_simobj", "real_bg_patch_all": "bg_patch_all", "abl_E1": "E1", "abl_E2": "E2",
         "abl_patch_simboxes": "patch_simboxes"}


def runs():
    out = {}
    for pat in PATTERNS:
        for f in sorted(glob.glob(str(REPO / "results" / pat))):
            j = json.loads(Path(f).read_text())
            stem, seed = Path(f).stem.rsplit("_s", 1)
            src = j.get("source") or "real"
            if "resnet18" in stem:
                src = "det2:" + (src if j.get("source") else stem)
            out[f"{Path(f).parent.parent.name}__{Path(f).stem}"] = {
                "set": SHORT.get(src, src), "seed": int(seed), "ckpt": j["checkpoint"], "stored": j["primary"],
                "backbone": j.get("backbone", "unet")}
    return out


def val():
    z = np.load(REPO / "data/rd_gate/cache/carrada_val.npz")
    b = np.concatenate([[0], np.cumsum(z["n_obj"])])
    gts = [z["objs"][b[i]:b[i + 1]] for i in range(len(z["n_obj"]))]
    return z, gts, np.array([str(k).split("/")[0] for k in z["keys"]])


# ------------------------------------------------------------------ GPU
def infer():
    import torch
    import torch.nn.functional as F
    from src.rd_detector import CenterNetRD                       # architecture only
    z, _, _ = val()
    dev = torch.device("cuda")
    X, T = torch.from_numpy(z["rd"]).to(dev), torch.from_numpy(z["sample_idx"]).to(dev)
    off = torch.arange(-4, 1, device=dev)
    DETS.mkdir(parents=True, exist_ok=True)
    for name, r in runs().items():
        dst = DETS / f"{name}.npz"
        if dst.exists():
            continue
        if not Path(r["ckpt"]).exists():
            print("MISSING CHECKPOINT", name, r["ckpt"], flush=True)
            continue
        m = CenterNetRD(backbone=r["backbone"]).to(dev)
        m.load_state_dict(torch.load(r["ckpt"], map_location=dev, weights_only=True))
        m.eval()
        st, rows = m.stride, []
        with torch.no_grad():
            for s in range(0, len(T), 64):
                with torch.autocast("cuda", dtype=torch.bfloat16):   # as the original evaluation
                    h, sz, of = m(X[T[s:s + 64].view(-1, 1) + off])
                p, sz, of = torch.sigmoid(h.float()), sz.float(), of.float()
                pk = p * (p == F.max_pool2d(p, 3, 1, 1))
                B, C, Ro, Do = p.shape
                sc, idx = pk.reshape(B, -1).topk(50)
                pix = idx % (Ro * Do)
                ri, di = pix // Do, pix % Do
                bi = torch.arange(B, device=dev).view(-1, 1).expand_as(ri)
                o = of[bi, :, ri, di]
                rows.append(torch.stack([(idx // (Ro * Do)).float(), sc, (ri + o[..., 0]) * st,
                                         (di + o[..., 1]) * st], -1).cpu().numpy())
        np.savez_compressed(dst, dets=np.concatenate(rows))
        print("done", name, flush=True)


# ------------------------------------------------------------------ CPU
_Z = {}


def data():
    if not _Z:
        _, gts, rec = val()
        recs = sorted(set(rec))
        fr = np.array([recs.index(r) for r in rec])
        ng = np.zeros((3, len(recs)))
        for f, g in enumerate(gts):
            for c in range(3):
                ng[c, fr[f]] += (g[:, 0] == c).sum()
        w = np.random.default_rng(0)
        _Z.update(gts=gts, recs=recs, fr=fr, ng=ng, W=np.array(
            [np.bincount(w.integers(0, len(recs), len(recs)), minlength=len(recs)) for _ in range(2000)], float))
    return _Z


def centres(g):
    return np.stack([(g[:, 1] + g[:, 3]) / 2, (g[:, 2] + g[:, 4]) / 2], 1) if len(g) else np.zeros((0, 2))


def weighted_primary(T, w, ng):
    aps = {1: [], 2: [], 4: []}
    for (c, rad), (tp, rr) in T.items():
        n = (ng[c] * w).sum()
        if n == 0:
            continue
        ww = w[rr]
        ctp, cfp = np.cumsum(tp * ww), np.cumsum((1 - tp) * ww)
        rec, prec = ctp / n, ctp / np.maximum(ctp + cfp, 1e-12)
        env = np.maximum.accumulate(prec[::-1])[::-1]
        aps[rad].append(float(np.sum(np.diff(rec, prepend=0) * env)))
    return float(np.mean([np.mean(v) for v in aps.values()]))


def confusion(dets, thr, gts, rad=4):
    """a9_rescore.confusion_1to1: greedy one-to-one, class-agnostic; columns called ped / cyc / car / missed."""
    M = np.zeros((3, 4), int)
    for D, G in zip(dets, gts):
        if not len(G):
            continue
        D, c, used = D[D[:, 1] >= thr], centres(G), np.zeros(len(G), bool)
        for row in D[np.argsort(-D[:, 1], kind="stable")]:
            dist = np.hypot(c[:, 0] - row[2], c[:, 1] - row[3])
            dist[used] = np.inf
            k = int(np.argmin(dist))
            if dist[k] <= rad:
                used[k] = True
                M[int(G[k, 0]), int(row[0])] += 1
        for k in np.where(~used)[0]:
            M[int(G[k, 0]), 3] += 1
    return M


def one(name):
    from audit_metric import primary
    d = data()
    gts, fr = d["gts"], d["fr"]
    D = [x[np.argsort(-x[:, 1], kind="stable")] for x in np.load(DETS / f"{name}.npz")["dets"]]
    p, per_r, per = primary(D, gts)
    ag = primary(D, gts, classes=(0,), agnostic=True)[0]
    T, off = {}, {c: [] for c in range(3)}
    for c in range(3):
        for rad in (1, 2, 4):
            sc, tp, rr = [], [], []
            for f, (x, G) in enumerate(zip(D, gts)):
                x, cc = x[x[:, 0] == c], centres(G[G[:, 0] == c])
                used = np.zeros(len(cc), bool)
                for row in x:
                    hit = False
                    if len(cc):
                        dist = np.hypot(cc[:, 0] - row[2], cc[:, 1] - row[3])
                        dist[used] = np.inf
                        k = int(np.argmin(dist))
                        if dist[k] <= rad:
                            used[k] = hit = True
                            if rad == 4:
                                off[c].append((row[2] - cc[k, 0], row[3] - cc[k, 1]))
                    sc.append(row[1]), tp.append(hit), rr.append(fr[f])
            o = np.argsort(-np.array(sc), kind="stable")
            T[(c, rad)] = (np.array(tp, float)[o], np.array(rr, int)[o])
    n = len(d["recs"])
    allsc = np.sort(np.concatenate([x[:, 1] for x in D]))[::-1]
    conf = {K: confusion(D, float(allsc[K - 1]), gts).tolist() for K in (1000, 2000, 4000)}
    return name, {
        "primary": p, "agnostic": ag, "per": {f"{CL[c]}@{r}": float(v) for (r, c), v in per.items()},
        "boot": [weighted_primary(T, w, d["ng"]) for w in d["W"]], "full": weighted_primary(T, np.ones(n), d["ng"]),
        "loro": [weighted_primary(T, np.where(np.arange(n) == i, 0., 1.), d["ng"]) for i in range(n)],
        "per_recording": [weighted_primary(T, np.where(np.arange(n) == i, 1., 0.), d["ng"]) for i in range(n)],
        "conf": conf, "ped_as_cyc": {K: M[0][1] / sum(M[0]) for K, M in conf.items()},
        "offset": {CL[c]: [float(np.mean([v[i] for v in off[c]])) for i in (0, 1)] if off[c] else None for c in off}}


def contrast(groups, coef):
    """Linear contrast of group means: estimate, Welch-Satterthwaite 95% interval and p."""
    from scipy import stats
    est = sum(k * np.mean(groups[g]) for g, k in coef.items())
    v = {g: k * k * np.var(groups[g], ddof=1) / len(groups[g]) for g, k in coef.items()}
    se = sum(v.values()) ** .5
    df = sum(v.values()) ** 2 / sum(x * x / (len(groups[g]) - 1) for g, x in v.items() if x > 0)
    h = stats.t.ppf(.975, df) * se
    return {"diff": float(est), "ci": [float(est - h), float(est + h)], "p": float(2 * stats.t.sf(abs(est) / se, df)),
            "df": float(df), "n": {g: len(groups[g]) for g in coef}}


def holm(rows):
    order, prev = sorted(rows, key=lambda k: rows[k]["p"]), 0.0
    for i, k in enumerate(order):
        prev = max(prev, min(1.0, (len(order) - i) * rows[k]["p"]))
        rows[k]["holm"] = prev


def D_(b, a):
    return {b: 1, a: -1}


def families():
    f = {
        "F1 look x boxes (registered)": ("primary", {
            "real patches, simulator boxes": D_("E2", "simobj"), "real patches, real boxes": D_("patch_all", "E1"),
            "real boxes, simulated objects": D_("E1", "simobj"), "real boxes, real patches": D_("patch_all", "E2"),
            "interaction": {"patch_all": 1, "E1": -1, "E2": -1, "simobj": 1}}),
        "F2 shortcut: pedestrians called cyclist, K = 2,000 (registered)": ("ped_as_cyc", {
            "partial mix, real boxes": D_("patch", "simobj"), "partial mix, simulator boxes": D_("patch_simboxes", "simobj"),
            "effect of the real boxes": D_("patch", "patch_simboxes"), "all classes real": D_("patch_all", "patch_simboxes")}),
        "F2 secondary outcome: truth score": ("primary", {
            "partial mix, real boxes": D_("patch", "simobj"), "partial mix, simulator boxes": D_("patch_simboxes", "simobj"),
            "effect of the real boxes": D_("patch", "patch_simboxes"), "all classes real": D_("patch_all", "patch_simboxes")}),
        "F3 background x objects (registered)": ("primary", {
            "real background, simulated objects": D_("bg_simobj", "simobj"),
            "real background, real patches": D_("bg_patch_all", "patch_all"),
            "real patches, simulated background": D_("patch_all", "simobj"),
            "real patches, real background": D_("bg_patch_all", "bg_simobj"),
            "interaction": {"bg_patch_all": 1, "bg_simobj": -1, "patch_all": -1, "simobj": 1}}),
        "L1 simulator first - real only, clip choice 0": ("primary", {
            f"N = {n}": D_(f"ft_b_n{n}", f"ft_a_n{n}") for n in (25, 50, 100, 250)}),
        "L2 generator first - real only, clip choice 0": ("primary", {
            f"N = {n}": D_(f"ft_c_n{n}", f"ft_a_n{n}") for n in (25, 50, 100, 250)}),
        "L3 equal training length, clip choice 0": ("primary", {
            **{f"N = {n}: 55,000 steps - 5,000 steps, real only": D_(f"ft_a55k_n{n}", f"ft_a_n{n}") for n in (25, 50)},
            **{f"N = {n}: simulator first - real only 55,000 steps": D_(f"ft_b_n{n}", f"ft_a55k_n{n}") for n in (25, 50)}}),
        "L4 simulator first - real only, mean of 3 clip choices per seed": ("primary", {
            f"N = {n}": D_(f"b{n}_mean3", f"a{n}_mean3") for n in (25, 50)}),
        "S simulators": ("primary", {"coherent - tuned": D_("coherent", "tuned"),
                                     "coherent - eng_obj_ped": D_("coherent", "eng_obj_ped"),
                                     "real positions - coherent": D_("simobj", "coherent")})}
    d = "det2:"
    f["G second detector (registered in second_detector_reduced_prereg.md)"] = ("primary", {
        "G1 coherent - tuned": D_(d + "coherent", d + "tuned"),
        "G2 coherent - eng_obj_ped": D_(d + "coherent", d + "eng_obj_ped"),
        "G3 real positions - coherent": D_(d + "real_scene_simobj", d + "coherent"),
        "G4 N = 25: simulator first - real only, mean of 3 clip choices": D_(d + "b25_mean3", d + "a25_mean3"),
        "G5 N = 25: generator first - real only": D_(d + "ft_c_n25", d + "ft_a_n25")})
    f["Second detector, N = 25, per clip choice and equal length (secondary, not corrected as registered tests)"] = (
        "primary", {**{f"clip choice {i}: simulator first - real only": D_(f"{d}ft_b_n25{x}", f"{d}ft_a_n25{x}")
                       for i, x in enumerate(("", "_d1", "_d2"))},
                    "simulator first - real only 55,000 steps": D_(d + "ft_b_n25", d + "ft_a55k_n25")})
    return f


def analyse():
    R = runs()
    names = [n for n in R if (DETS / f"{n}.npz").exists()]
    with Pool(8) as pool:
        A = dict(pool.map(one, names, chunksize=1))
    by = {}
    for n in names:
        by.setdefault(R[n]["set"], {})[R[n]["seed"]] = n
    get = {"primary": lambda n: R[n]["stored"], "ped_as_cyc": lambda n: A[n]["ped_as_cyc"][2000]}
    G = {k: {s: [g(d[i]) for i in sorted(d)] for s, d in by.items()} for k, g in get.items()}
    boot = {s: np.mean([A[n]["boot"] for n in d.values()], 0) for s, d in by.items()}
    loro = {s: np.mean([A[n]["loro"] for n in d.values()], 0) for s, d in by.items()}
    for d, n, arm in ((d, n, arm) for d in ("", "det2:") for n in (25, 50) for arm in "ab"):
        sets, key = [f"{d}ft_{arm}_n{n}{x}" for x in ("", "_d1", "_d2")], f"{d}{arm}{n}_mean3"
        m = {len(by.get(s, {})) for s in sets}
        if len(m) == 1 and min(m) >= 2:
            G["primary"][key] = [float(np.mean([G["primary"][s][k] for s in sets])) for k in range(min(m))]
            boot[key], loro[key] = (np.mean([q[s] for s in sets], 0) for q in (boot, loro))
    res = {"n_runs": len(names), "missing": [n for n in R if n not in names], "recordings": data()["recs"],
           "rescoring": {n: {"stored": R[n]["stored"], "independent": A[n]["primary"]} for n in names}, "families": {}}
    dif = {n: abs(v["stored"] - v["independent"]) for n, v in res["rescoring"].items()}
    worst = max(dif, key=dif.get)
    res["rescoring_max_abs_diff"] = {"run": worst, "diff": dif[worst]}
    L = ["# Phase 0 checks (generated by scripts/rd_phase0_analysis.py)", "",
         f"{len(names)} final checkpoints, real CARRADA val only. Rescored with the independent decoder and metric: largest "
         f"difference from the stored score {dif[worst]:.4f} ({worst}); median {np.median(list(dif.values())):.5f}.", "",
         "Seed interval = Welch 95%. Holm is applied within each family. Recording interval = 95% bootstrap over the "
         f"{len(res['recordings'])} val recordings with the trained models fixed; the last column says whether the sign "
         "survives leaving out each recording. L1-L4 and S were grouped into families after the means were known.", ""]
    for fam, (outcome, members) in families().items():
        rows = {k: contrast(G[outcome], c) for k, c in members.items()
                if all(len(G[outcome].get(g, [])) >= 2 for g in c)}
        if not rows:
            continue
        holm(rows)
        L += [f"## {fam}", "", "| contrast | difference | seed 95% interval | p | Holm p | recording 95% interval | sign holds |",
              "|---|---|---|---|---|---|---|"]
        for k, r in rows.items():
            if outcome == "primary":
                c = members[k]
                b, lo = sum(v * boot[g] for g, v in c.items()), sum(v * loro[g] for g, v in c.items())
                r["recording_ci"] = [float(x) for x in np.percentile(b, (2.5, 97.5))]
                r["loro"] = [float(x) for x in lo]
                r["loro_sign"] = bool((np.sign(lo) == np.sign(r["diff"])).all())
            ci = r.get("recording_ci")
            L.append(f"| {k} | {r['diff']:+.3f} | [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['p']:.3f} | {r['holm']:.3f} | "
                     + (f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | {'yes' if r['loro_sign'] else 'no'} |" if ci else "- | - |"))
        L.append("")
        res["families"][fam] = rows
    L += ["## Pedestrians called cyclist (of 835), same number of detections per model", "",
          "| set | K = 1,000 | K = 2,000 (registered) | K = 4,000 | seeds at K = 2,000 |", "|---|---|---|---|---|"]
    for s in ("real", "coherent", "simobj", "patch", "patch_simboxes", "patch_all", "E1", "E2", "bg_simobj", "bg_patch_all"):
        if s in by:
            v = {K: [A[n]["ped_as_cyc"][K] for _, n in sorted(by[s].items())] for K in (1000, 2000, 4000)}
            L.append(f"| {s} | " + " | ".join(f"{100 * np.mean(v[K]):.1f}%" for K in v) + " | "
                     + ", ".join(f"{100 * x:.1f}%" for x in v[2000]) + " |")
    L += ["", "## Every set", "", "| set | n | stored mean | independent mean | class-agnostic | ped | cyc | car | "
          "centre offset, range / Doppler (ped; cyc; car) |", "|" + "---|" * 9]
    for s, d in sorted(by.items(), key=lambda t: -np.mean([R[n]["stored"] for n in t[1].values()])):
        ns = list(d.values())
        ap = [np.mean([A[n]["per"][f"{c}@{r}"] for n in ns for r in (1, 2, 4)]) for c in CL]
        o = ["{:+.2f} / {:+.2f}".format(*np.mean([A[n]["offset"][c] for n in ns if A[n]["offset"][c]], 0)) for c in CL]
        L.append(f"| {s} | {len(ns)} | {np.mean([R[n]['stored'] for n in ns]):.3f} | {np.mean([A[n]['primary'] for n in ns]):.3f}"
                 f" | {np.mean([A[n]['agnostic'] for n in ns]):.3f} | " + " | ".join(f"{x:.3f}" for x in ap)
                 + " | " + "; ".join(o) + " |")
    res["runs"] = {n: {k: v for k, v in A[n].items() if k != "boot"} for n in names}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase0.json").write_text(json.dumps(res, indent=1))
    (REPO / "docs/notes/phase0_results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:75]))


if __name__ == "__main__":
    {"infer": infer, "analyse": analyse}[sys.argv[1]]()
