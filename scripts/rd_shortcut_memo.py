"""Reviewer item 4: the shortcut confusion counts and a whole-train-set memorisation search. Inference only, real VAL
for detectors (never test); generated TRAINING samples vs the real TRAINING split for memorisation.

1. Confusion (definition of scripts/rd_step6_diagnose.py, the source of the 15% / 71% figures): a real val object is
   "found" if a detection of ANY class with score >= thr has its centre within `radius` cells of the box centre
   (Doppler circular); "called" = the class of the nearest such detection. Reported per model and seed, for
   thr in {0.05, 0.1, 0.3} x radius in {2, 4} (the published numbers: thr 0.1, radius 4, seed 1), with the
   pedestrian -> cyclist share = called cyclist / found pedestrians.
2. Memorisation, nearest neighbour over the WHOLE real train split (8,088 frames, all 18 recordings), not one source
   frame: for 300 random generated training samples with objects (seed 0) of each DiT set (gen_real_scenes, gen_n25,
   gen_n50, gen_n100, gen_n250), Pearson correlation of frame t with every real train frame, on the whole map and on
   the generated sample's object region (its boxes padded by 2 cells, the same cells in every real frame).
   Reported: the median best-match correlation, how often the best match is the sample's own source frame (or within
   +/- 3 frames of it), the source frame's rank, and the share of samples whose best match exceeds the real data's
   own next-frame correlation (source vs source + 1) by > 0.10 (rd_gen_memorisation.py's margin).
   A best match over 8,088 frames is high by selection alone, so the null is the same search for 300 random REAL
   train frames with objects (seed 0), excluding their own recording: "best_other_recording". Generated samples are
   reported with the same exclusion (best match outside the source recording) next to their best match overall.

    python scripts/rd_shortcut_memo.py      -> results/rd_shortcut/confusion.json, memorisation_nn.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_train import GPUData, predict  # noqa: E402
from src.rd_detector import CenterNetRD  # noqa: E402
from src.rd_tasks import RDSplit, carrada_sequences  # noqa: E402

OUT = REPO / "results/rd_shortcut"
NAMES, D = ("pedestrian", "cyclist", "car"), 64
THRS, RADII = (0.05, 0.1, 0.3), (2.0, 4.0)
U = "unet_lr0.001_e200"
MODELS = {"real": [f"data/rd_gate/runs/{U}_s{k}/final.pt" for k in (1, 2, 3)],
          "coherent": [f"data/rd_truth/runs/coherent_{U}_s{k}/final.pt" for k in (1, 2, 3)],
          "real_scene_patch": [f"data/rd_step6/runs/real_scene_patch_{U}_s{k}/final.pt" for k in (1, 2, 3)],
          "real_scene_simobj": [f"data/rd_step7/runs/real_scene_simobj_{U}_s{k}/final.pt" for k in (1, 2, 3)],
          "real_scene_patch_all": [f"data/rd_step7/runs/real_scene_patch_all_{U}_s{k}/final.pt" for k in (1, 2, 3)],
          "real_bg_patch_all": [f"data/rd_gapladder/runs/real_bg_patch_all_{U}_s{k}/final.pt" for k in (1, 2, 3)],
          "real_patch_shuffled": [f"data/rd_gapladder/runs/real_patch_shuffled_{U}_s{k}/final.pt" for k in (1, 2, 3)]}
GEN = ("gen_real_scenes", "gen_n25", "gen_n50", "gen_n100", "gen_n250")
N_MEM, PAD, MARGIN = 300, 2, 0.10


def found(gts, dets, thr, radius):
    res = {}
    for k in range(3):
        n, called = 0, {c: 0 for c in NAMES}
        for g, d in zip(gts, dets):
            d = d[d[:, 1] >= thr]
            for obj in g[g[:, 0] == k]:
                n += 1
                if not len(d):
                    continue
                cr, cd = (obj[1] + obj[3]) / 2, (obj[2] + obj[4]) / 2
                dd = np.abs(d[:, 3] - cd)
                dist = np.hypot(d[:, 2] - cr, np.minimum(dd, D - dd))
                if dist.min() <= radius:
                    called[NAMES[int(d[np.argmin(dist), 0])]] += 1
        f = sum(called.values())
        res[NAMES[k]] = {"real_objects": n, "found": f, **{f"called_{c}": v for c, v in called.items()}}
    p = res["pedestrian"]
    res["ped_to_cyclist_share"] = p["called_cyclist"] / p["found"] if p["found"] else None
    return res


def confusion(dev):
    cfg = yaml.safe_load((REPO / "configs/rd_gate.yaml").read_text())
    val = GPUData(RDSplit("carrada", "val"), dev)
    gts = [np.asarray(g, float).reshape(-1, 5) for g in val.gts]
    out = {}
    for name, paths in MODELS.items():
        for k, p in enumerate(paths, 1):
            if not (REPO / p).exists():
                continue
            m = CenterNetRD(3, cfg["model"]["in_frames"], "unet", cfg["model"]["width"]).to(dev)
            m.load_state_dict(torch.load(REPO / p, map_location=dev, weights_only=True))
            dets = [np.asarray(d, float).reshape(-1, 8) for d in predict(m, val, cfg["eval"]["top_k"])]
            out.setdefault(name, {})[k] = {f"thr{t}_r{r:g}": found(gts, dets, t, r) for t in THRS for r in RADII}
            s = out[name][k]["thr0.1_r4"]
            print(name, k, "ped found", s["pedestrian"]["found"], "of", s["pedestrian"]["real_objects"],
                  "-> cyclist share", round(s["ped_to_cyclist_share"], 3), flush=True)
    summary = {}
    for name, seeds in out.items():
        for key in seeds[min(seeds)]:
            v = [seeds[k][key]["ped_to_cyclist_share"] for k in seeds]
            summary.setdefault(name, {})[key] = {"per_seed": dict(zip(seeds, v)), "mean": float(np.mean(v)),
                                                 "found_ped_per_seed": [seeds[k][key]["pedestrian"]["found"]
                                                                        for k in seeds]}
    return {"definition": "found = any-class detection with score >= thr within radius cells of the box centre "
                          "(Doppler circular); called = nearest such detection's class; published: thr 0.1, "
                          "radius 4, seed 1", "per_model": out, "ped_to_cyclist": summary}


def memorisation(dev):
    import scripts.rd_gen_real_scenes as G
    real = RDSplit("carrada", "train")
    index, start = {}, 0
    for seq, frames in carrada_sequences("train"):
        index.update({(seq, f): (start + j, seq) for j, f in enumerate(frames)})
        start += len(frames)
    R = torch.from_numpy(real.rd).to(dev).flatten(1).float()                  # 8,088 x 16,384
    rec = np.array([None] * len(real.rd), dtype=object)
    for (seq, _), (i, s) in index.items():
        rec[i] = s
    Rz = (R - R.mean(1, keepdim=True)) / R.std(1, keepdim=True)
    def search(x, boxes, src_idx, src_rec):
        whole = (Rz @ ((x.flatten() - x.mean()) / x.std())) / x.numel()
        mask = torch.zeros_like(x, dtype=torch.bool)
        for _, r1, d1, r2, d2 in np.asarray(boxes).reshape(-1, 5):
            mask[max(0, r1 - PAD):r2 + PAD + 1, max(0, d1 - PAD):d2 + PAD + 1] = True
        m = mask.flatten()
        Rm = R[:, m]
        Rm = (Rm - Rm.mean(1, keepdim=True)) / (Rm.std(1, keepdim=True) + 1e-6)
        xm = x.flatten()[m]
        obj = (Rm @ ((xm - xm.mean()) / (xm.std() + 1e-6))) / m.sum()
        other = torch.from_numpy(rec != src_rec).to(dev)
        return {nm: float(v.masked_fill(~other, -2).max()) for nm, v in (("whole_map", whole), ("object_region", obj))}

    res = {}
    real_cand = [i for i, o in zip(real.sample_idx, real.objects) if len(o)]
    null = []
    for i in np.random.default_rng(0).choice(real_cand, size=N_MEM, replace=False):
        i = int(i)
        null.append(search(torch.from_numpy(np.asarray(real.rd[i])).to(dev).float(),
                           real.objects[list(real.sample_idx).index(i)], i, rec[i]))
    res["real_null"] = {"n": len(null), "median_best_other_recording":
                        {nm: float(np.median([r[nm] for r in null])) for nm in ("whole_map", "object_region")}}
    print("real null", res["real_null"], flush=True)
    for src in GEN:
        c = G.RDCache(src, "train")
        cand = [i for i, o in enumerate(c.objects) if len(o)]
        pick = np.random.default_rng(0).choice(cand, size=min(N_MEM, len(cand)), replace=False)
        rows = []
        for i in pick:
            key = str(c.keys[i]).split("/")
            src_idx, src_rec = index[(key[2], key[3])]
            x = torch.from_numpy(np.asarray(c.rd[int(c.sample_idx[i])])).to(dev).float()
            whole = (Rz @ ((x.flatten() - x.mean()) / x.std())) / x.numel()
            mask = torch.zeros_like(x, dtype=torch.bool)
            for _, r1, d1, r2, d2 in np.asarray(c.objects[i]).reshape(-1, 5):
                mask[max(0, r1 - PAD):r2 + PAD + 1, max(0, d1 - PAD):d2 + PAD + 1] = True
            m = mask.flatten()
            Rm = R[:, m]
            Rm = (Rm - Rm.mean(1, keepdim=True)) / (Rm.std(1, keepdim=True) + 1e-6)
            xm = x.flatten()[m]
            obj = (Rm @ ((xm - xm.mean()) / (xm.std() + 1e-6))) / m.sum()
            row = {}
            for nm, s in (("whole_map", whole), ("object_region", obj)):
                s = s.cpu().numpy()
                best = int(s.argmax())
                nxt = src_idx + 1 if src_idx + 1 < len(rec) and rec[src_idx + 1] == src_rec else src_idx - 1
                row[nm] = {"best": float(s[best]), "best_is_source": best == src_idx,
                           "best_within_3_of_source": rec[best] == src_rec and abs(best - src_idx) <= 3,
                           "best_same_recording": rec[best] == src_rec,
                           "source_rank": int((s > s[src_idx]).sum()), "source": float(s[src_idx]),
                           "real_next_frame": float(((Rz[src_idx] * Rz[nxt]).mean() if nm == "whole_map" else
                                                     (Rm[src_idx] * Rm[nxt]).mean()).item())}
            bo = search(x, c.objects[i], src_idx, src_rec)
            for nm in bo:
                row[nm]["best_other_recording"] = bo[nm]
            rows.append(row)
        summ = {}
        for nm in ("whole_map", "object_region"):
            v = [r[nm] for r in rows]
            summ[nm] = {"median_best": float(np.median([r["best"] for r in v])),
                        "median_source": float(np.median([r["source"] for r in v])),
                        "median_real_next_frame": float(np.median([r["real_next_frame"] for r in v])),
                        "share_best_is_source": float(np.mean([r["best_is_source"] for r in v])),
                        "share_best_within_3_frames_of_source": float(np.mean([r["best_within_3_of_source"]
                                                                               for r in v])),
                        "share_best_same_recording": float(np.mean([r["best_same_recording"] for r in v])),
                        "median_source_rank": float(np.median([r["source_rank"] for r in v])),
                        "median_best_other_recording": float(np.median([r["best_other_recording"] for r in v])),
                        "share_best_above_real_next_frame_plus_0.10": float(np.mean(
                            [r["best"] > r["real_next_frame"] + MARGIN for r in v]))}
        res[src] = {"n": len(rows), "summary": summ}
        print(src, json.dumps(summ["object_region"]), flush=True)
    return {"reference": "real CARRADA train, all 8,088 frames (18 recordings)", "n_per_set": N_MEM, "pad": PAD,
            "margin": MARGIN, "sets": res}


def main():
    dev = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        if "--memo-only" not in sys.argv:
            (OUT / "confusion.json").write_text(json.dumps(confusion(dev), indent=1))
        (OUT / "memorisation_nn.json").write_text(json.dumps(memorisation(dev), indent=1))


if __name__ == "__main__":
    main()
