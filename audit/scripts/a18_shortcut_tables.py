"""AUDIT A18: Part 2 tables from audit/out/a9_rescore.json (GPU-bf16 detections, independent metric)."""
import json
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[1]; r = json.loads((A / "out/a9_rescore.json").read_text())
SETS = ["real", "coherent", "real_scene_simobj", "real_scene_patch", "real_scene_patch_all", "real_bg_patch_all", "real_patch_shuffled"]
def nm(k):
    s = k.split("__")[1].replace("_unet_lr0.001_e200", ""); return ("real" + s[-3:]) if s.startswith("unet") else s
rows = {nm(k): v for k, v in r.items()}
out = {}
print("Pedestrian row (835 real val pedestrians): called ped / cyc / car / missed; found; cyc share of found")
for S in SETS:
    for k in sorted(x for x in rows if x.rsplit("_s", 1)[0] == S):
        v = rows[k]; o = {}
        for key in ("conf_1to1_thr0.1_r4", "conf_repo_thr0.1_r4", "conf_1to1_thr0.05_r2", "conf_1to1_thr0.3_r4", "conf_1to1_topK1000_r4", "conf_1to1_topK2000_r4", "conf_1to1_topK4000_r4"):
            M = np.array(v[key]); f = M[:, :3].sum(1)
            o[key] = {"matrix_rows_ped_cyc_car__cols_ped_cyc_car_missed": M.tolist(), "found": f.tolist(), "recall_any_class": (f / M.sum(1)).tolist(),
                      "recall_correct_class": (np.diag(M[:, :3]) / M.sum(1)).tolist(), "ped_to_cyc_conditional": float(M[0, 1] / max(f[0], 1)), "ped_to_cyc_unconditional": float(M[0, 1] / M[0].sum())}
        o["agnostic_ap"] = v["agnostic_ap"]; o["primary"] = v["stored_primary"]; o["ped_ap"] = [v["per"][f"pedestrian@{x}"] for x in (1, 2, 4)]
        o["offsets_r4"] = v["offsets_r4"]; o["gt_heat_r4_by_class"] = v["gt_heat_r4_by_class"]; o["per_recording_primary"] = v["per_recording_primary"]
        o["thr_topK2000"] = v["thr_topK2000"]; out[k] = o
        a = o["conf_1to1_thr0.1_r4"]; b = o["conf_repo_thr0.1_r4"]; c = o["conf_1to1_topK2000_r4"]
        P = a["matrix_rows_ped_cyc_car__cols_ped_cyc_car_missed"][0]; Q = c["matrix_rows_ped_cyc_car__cols_ped_cyc_car_missed"][0]
        print(f"{k:26s} 1to1 thr.1 r4: {P} found {a['found'][0]} cyc|found {a['ped_to_cyc_conditional']:.1%} uncond {a['ped_to_cyc_unconditional']:.1%} | repo found {b['found'][0]} cyc {b['matrix_rows_ped_cyc_car__cols_ped_cyc_car_missed'][0][1]} ({b['ped_to_cyc_conditional']:.1%}) | top2000 (thr {o['thr_topK2000']:.3f}): {Q} | agnAP@4 {o['agnostic_ap']['@4']:.3f} pedAP {[round(x,3) for x in o['ped_ap']]}")
(A / "out/a18_shortcut_tables.json").write_text(json.dumps(out, indent=1))
