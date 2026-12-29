"""Reviewer item 7: reproducibility table, one row per dataset variant (training source) with its parent family, the
exact intervention, its real-data access (docs/notes/budget_audit.md), seeds and scores present, and the prereg file
with the dated commit that first added a result. Reads every truth/fine-tune run (scripts/journal_pack.collect).

    python scripts/rd_repro_table.py   -> results/paper/variants.csv, docs/notes/reproducibility.md
"""
import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.journal_pack import Runs, collect  # noqa: E402

SPEC = "none (published specs; scene assumptions configured in src/coherent_sim.py)"
FIT50 = "fitted pieces from radSeq carrada_seq_n50 (50 train windows; results/tuning/carrada.json)"
TRAIN_PATCH = "real TRAIN patches (src/rd_step5.real_windows) and real TRAIN labels (scene table)"
V = {  # set: (family, parent, intervention, real-data access)
    "real": ("real", "–", "real CARRADA train, gate recipe (U-Net, lr 1e-3, 200 epochs)", "real train (18 recordings)"),
    "coherent": ("coherent renderer", "–", "physics-first coherent simulator, default spec and scenario", SPEC),
    "spec": ("other", "–", "older spec-only simulator (src/carrada_sim.py)", SPEC),
    "tuned": ("tuned renderer", "spec", "old simulator with real-fitted switches (results/tuning/best.json)", FIT50),
    "blobs": ("other", "real labels", "Gaussian blobs at the real train boxes on white noise (no physics)",
              "real train boxes"),
    **{f"swap_{k}": ("coherent renderer", "coherent", f"coherent with tuned's {k} (one component swapped)", FIT50 if k in
                     ("scenes", "background", "labels") else SPEC)
       for k in ("scenes", "strength", "background", "snr", "windows", "labels")},
    **{f"rev_{k}": ("tuned renderer", "tuned", f"tuned with coherent's {k} (one component swapped back)", FIT50)
       for k in ("scenes", "strength", "background", "snr", "windows", "labels")},
    "eng_temporal": ("coherent renderer", "coherent", "old engine's per-frame random phases and RCS re-draws", SPEC),
    "eng_noise": ("coherent renderer", "coherent", "old engine's post-FFT white noise", SPEC),
    "eng_objects": ("coherent renderer", "coherent", "old engine's point object models, all classes", SPEC),
    "eng_obj_ped": ("coherent renderer", "eng_objects", "old point model for pedestrians only", SPEC),
    "eng_obj_cyc": ("coherent renderer", "eng_objects", "old point model for cyclists only", SPEC),
    "eng_obj_car": ("coherent renderer", "eng_objects", "old point model for cars only", SPEC),
    "eng_temporal_noise": ("coherent renderer", "coherent", "eng_temporal + eng_noise", SPEC),
    "car_fixed": ("coherent renderer", "coherent", "car + rolling-rim micro-Doppler and body scatterers, shares fitted "
                  "to real train footprints", "real train footprints (rd_step5/calibration.json)"),
    "cyc_fixed": ("coherent renderer", "coherent", "cyclist with larger rim share + pedalling feet, fitted the same way",
                  "real train footprints"),
    "real_car_patch": ("coherent renderer", "coherent", "simulated cars replaced by matched real train car patches",
                       TRAIN_PATCH),
    "real_cyc_patch": ("coherent renderer", "coherent", "simulated cyclists replaced by matched real train patches",
                       TRAIN_PATCH),
    "real_scene_patch": ("coherent renderer", "swap_scenes (step 6)", "real train scenes + real car and cyclist "
                         "patches; pedestrians and background simulated", TRAIN_PATCH),
    "real_scene_simobj": ("coherent renderer", "real_scene_patch", "real train scenes, coherent's own objects",
                          "real train labels"),
    "real_scene_patch_all": ("coherent renderer", "real_scene_patch", "real train scenes + real patches, all classes",
                             TRAIN_PATCH),
    "real_bg_simobj": ("real background", "real_scene_simobj", "coherent objects on real empty train windows",
                       "real train labels + real empty train windows"),
    "real_bg_patch_all": ("real background", "real_scene_patch_all", "real patches on real empty train windows",
                          TRAIN_PATCH + " + real empty train windows"),
    "real_patch_shuffled": ("coherent renderer", "real_scene_patch_all", "patches permuted within class across objects",
                            TRAIN_PATCH),
    "abl_E1": ("coherent renderer", "real_scene_simobj", "coherent's objects with the real donor boxes",
               "real train labels and boxes"),
    "abl_E2": ("coherent renderer", "real_scene_patch_all", "real patches with the simulator's boxes", TRAIN_PATCH),
    "abl_patch_simboxes": ("coherent renderer", "real_scene_patch", "step-6 maps with the simulator's boxes",
                           TRAIN_PATCH),
    "gen_real_scenes": ("DiT generator", "–", "radSeq DiT fine-tuned on all train windows, real object lists",
                        "real train maps + labels; snapshot chosen on real val"),
    **{f"recipe_R{i}": ("coherent renderer", "coherent", t, a) for i, t, a in (
        (1, "scene sampler fitted to real_n25's labels", "real_n25 labels (25 windows)"),
        (2, "wider ranges and speeds (×1.5)", SPEC), (3, "half the cars close and slow", SPEC),
        (4, "class mix 40/40/20", SPEC))},
}
for n in (25, 50, 100, 250):
    V[f"gen_n{n}"] = ("DiT generator", "gen_real_scenes recipe", f"DiT fine-tuned on {n} windows, their object lists",
                      f"{n} real train windows; snapshot chosen on real val")
    V[f"gen_simscenes_n{n}"] = ("DiT generator", f"gen_n{n}", "DiT(N) drawing coherent's scenes",
                                f"{n} real train windows (via the DiT); snapshot chosen on real val")
    V[f"transplant_n{n}"] = ("coherent renderer", "coherent", f"{n} windows' real object tracks moved onto coherent "
                             "backgrounds (physics-consistent shifts)", f"{n} real train windows")
    for arm, init in (("a", "random init"), ("b", "coherent detector"), ("c", f"gen_n{n} detector"),
                      ("d", f"gen_simscenes_n{n} detector"), ("e", f"transplant_n{n} detector")):
        V[f"ft_{arm}_n{n}"] = (f"low-data arm {arm}", init, f"{init} → 5,000-step fine-tune on real_n{n}",
                               f"{n} real train windows" + ("; generator snapshot chosen on real val" if arm in "cd"
                                                            else ""))
    for d in (1, 2):
        for arm in "ab":
            V[f"ft_{arm}_n{n}_d{d}"] = (f"low-data arm {arm}", f"ft_{arm}_n{n}", f"as ft_{arm}_n{n} on subset draw {d}",
                                        f"{n} real train windows (draw {d})")
    V[f"ft_a55k_n{n}"] = ("low-data arm a", f"ft_a_n{n}", "arm a with 55,000 steps (compute-matched to arm b)",
                          f"{n} real train windows")
for r in (1, 2, 3, 4):
    V[f"ft_R{r}_n25"] = ("low-data recipe", f"recipe_R{r}", f"recipe_R{r} detector → real-25 fine-tune",
                         "25 real train windows")


def dated(commit):
    if commit in ("uncommitted", ""):
        return "uncommitted"
    r = subprocess.run(["git", "show", "-s", "--format=%h %ad", "--date=short", commit], cwd=REPO, capture_output=True,
                       text=True)
    return r.stdout.strip()


def main():
    rows = collect()
    runs = Runs(rows)
    out = []
    for s in sorted(runs.by):
        if s.startswith(("real_grid", "tmvanet")):
            continue
        base = s.removeprefix("det2:")
        fam, parent, what, access = V.get(base, ("?", "?", "?", "?"))
        if s.startswith("det2:"):
            fam, what = "second detector (ResNet-18)", f"{base} trained with the ResNet-18 CenterNet"
        seeds = runs.seeds(s)
        rr = [r for r in rows if r["set"] == s]
        first = min(rr, key=lambda r: dated(r["commit"]))
        out.append({"set": s, "family": fam, "parent": parent, "intervention": what, "real_data_access": access,
                    "seeds": " ".join(map(str, seeds)), "scores": " ".join(f"{v:.4f}" for v in seeds.values()),
                    "mean": f"{np.mean(list(seeds.values())):.4f}" if seeds else "",
                    "prereg": first["prereg"], "first_result_commit": dated(first["commit"])})
    with open(REPO / "results/paper/variants.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    L = ["# Reproducibility table (generated by scripts/rd_repro_table.py; one row per dataset variant)", "",
         "Scores = real-val primary per seed (seed order as listed). Per-run rows (with per-class AP and the commit of "
         "each result file): results/paper/experiments.csv. Real-data access: docs/notes/budget_audit.md.", "",
         "| set | family | parent | intervention | real-data access | seeds | scores | mean | prereg | first result |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append("| " + " | ".join(str(r[k]) for k in r) + " |")
    missing = [r["set"] for r in out if r["family"] == "?"]
    if missing:
        L += ["", "No intervention text yet for: " + ", ".join(missing)]
    (REPO / "docs/notes/reproducibility.md").write_text("\n".join(L) + "\n")
    print(len(out), "variants; missing text:", missing)


if __name__ == "__main__":
    main()
