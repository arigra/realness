"""AUDIT A3: per-radius, per-class centre AP of the stored val JSONs (no recomputation; reads stored numbers)."""
import json, glob
from pathlib import Path
import numpy as np
R = Path("/truenas/home/arigra/permuter/ariGranevich/realness/results")
G = {"real": "rd_gate/val/unet_lr0.001_e200_s[123].json", "coherent": "rd_truth/val/coherent_unet_lr0.001_e200_s*.json",
     "tuned": "rd_truth/val/tuned_unet_lr0.001_e200_s*.json",
     "real_scene_simobj": "rd_step7/val/real_scene_simobj_unet*_s*.json", "real_scene_patch": "rd_step6/val/real_scene_patch_unet*_s*.json",
     "real_scene_patch_all": "rd_step7/val/real_scene_patch_all_unet*_s*.json", "real_bg_simobj": "rd_step8/val/real_bg_simobj_unet*_s*.json",
     "real_bg_patch_all": "rd_gapladder/val/real_bg_patch_all_unet*_s*.json", "real_patch_shuffled": "rd_gapladder/val/real_patch_shuffled_unet*_s*.json",
     "gen_real_scenes": "rd_gen/val/gen_real_scenes_unet*_s*.json"}
out = {}
print(f"{'set':22s} n  primary | AP@1 AP@2 AP@4 | ped@1 ped@2 ped@4 | cyc@1 cyc@2 cyc@4 | car@1 car@2 car@4 | box@.1 box@.3")
for k, pat in G.items():
    fs = sorted(glob.glob(str(R / pat)))
    js = [json.load(open(f)) for f in fs]
    if not js: continue
    m = lambda key: float(np.mean([j[key] for j in js]))
    row = {"files": [Path(f).name for f in fs], "primary_recomputed": float(np.mean([np.mean([j[f"centre_ap@{r}"] for r in (1, 2, 4)]) for j in js])),
           "primary_stored": m("primary")}
    for r in (1, 2, 4):
        row[f"ap{r}"] = m(f"centre_ap@{r}")
        for c in ("pedestrian", "cyclist", "car"):
            row[f"{c}{r}"] = m(f"centre_ap@{r}/{c}")
    row["box0.1"], row["box0.3"] = m("box_ap@0.1"), m("box_ap@0.3")
    out[k] = row
    print(f"{k:22s} {len(js)}  {row['primary_stored']:.3f}  | {row['ap1']:.3f} {row['ap2']:.3f} {row['ap4']:.3f} | " +
          " | ".join(" ".join(f"{row[f'{c}{r}']:.3f}" for r in (1, 2, 4)) for c in ("pedestrian", "cyclist", "car")) + f" | {row['box0.1']:.3f} {row['box0.3']:.3f}")
    assert abs(row["primary_recomputed"] - row["primary_stored"]) < 1e-9, k
(Path(__file__).resolve().parents[1] / "out/a3_per_radius.json").write_text(json.dumps(out, indent=1))
