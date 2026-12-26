"""AUDIT A6: sequence 00005 frame 04 in every real-scene set (train and val): objects, box centres, peaks; figure."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
SIM = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
SETS = {"real_scene_simobj": "coherent_step7/real_scene_simobj", "real_scene_patch": "coherent_step6/real_scene_patch",
        "real_scene_patch_all": "coherent_step7/real_scene_patch_all", "real_bg_simobj": "coherent_step8/real_bg_simobj",
        "real_bg_patch_all": "gap_ladder/real_bg_patch_all", "real_patch_shuffled": "gap_ladder/real_patch_shuffled"}
A = Path("/truenas/home/arigra/permuter/ariGranevich/realness/audit")
res = {}
for split in ("train", "val"):
    fig, ax = plt.subplots(1, 6, figsize=(18, 5), sharey=True)
    for j, (k, p) in enumerate(SETS.items()):
        z = np.load(SIM / p / "rd_task" / f"{split}.npz", mmap_mode="r")
        keys = list(z["keys"]); i = keys.index(f"{k}/00005/04")
        b = np.concatenate([[0], np.cumsum(z["n_obj"])]); o = np.asarray(z["objs"][b[i]:b[i + 1]])
        x = np.asarray(z["rd"][z["sample_idx"][i]])
        rows = []
        for c, r1, d1, r2, d2 in o:
            sub = x[r1:r2 + 1, d1:d2 + 1]; pi, pj = np.unravel_index(np.argmax(sub), sub.shape)
            rows.append({"cls": int(c), "box": [int(r1), int(d1), int(r2), int(d2)], "centre": [(r1 + r2) / 2, (d1 + d2) / 2], "peak_in_box": [int(r1 + pi), int(d1 + pj)]})
        res[f"{split}/{k}"] = rows
        ax[j].imshow(x, origin="lower", aspect="auto", cmap="viridis")
        for rw in rows:
            r1, d1, r2, d2 = rw["box"]
            ax[j].add_patch(mp.Rectangle((d1 - .5, r1 - .5), d2 - d1 + 1, r2 - r1 + 1, fill=False, ec=["w", "r", "orange"][rw["cls"]]))
            ax[j].plot(rw["centre"][1], rw["centre"][0], "+", c=["w", "r", "orange"][rw["cls"]])
        ax[j].set_title(f"{k}\n{split} 00005/04", fontsize=8); ax[j].set_xlabel("Doppler")
    ax[0].set_ylabel("range"); fig.tight_layout(); fig.savefig(A / f"figs/a6_00005_04_{split}.png", dpi=90); plt.close(fig)
(A / "out/a6_example_00005.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, [(r["cls"], r["box"], r["centre"], r["peak_in_box"]) for r in v])
