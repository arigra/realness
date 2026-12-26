"""AUDIT A7: CenterNet training targets implied by the cached boxes (independent re-derivation of the
CenterNet radius formula, Zhou et al. 2019 / reference gaussian_radius, min_overlap 0.7; stride 1).
Per set/class: Gaussian radius, sigma=(2r+1)/6, centre cell, sub-cell offset (0 or 0.5), extent target."""
import json
from pathlib import Path
import numpy as np
SIM = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
REAL = Path("/truenas/home/arigra/permuter/ariGranevich/realness/data/rd_gate/cache")
SETS = {"REAL_val": REAL / "carrada_val.npz", "REAL_train": REAL / "carrada_train.npz",
        "real_scene_simobj": SIM / "coherent_step7/real_scene_simobj/rd_task/train.npz",
        "real_scene_patch": SIM / "coherent_step6/real_scene_patch/rd_task/train.npz",
        "real_scene_patch_all": SIM / "coherent_step7/real_scene_patch_all/rd_task/train.npz",
        "real_patch_shuffled": SIM / "gap_ladder/real_patch_shuffled/rd_task/train.npz",
        "coherent": SIM / "coherent/rd_task/train.npz"}


def radius(h, w, mo=0.7):
    # three CenterNet cases: the min over corner-shift solutions of the quadratic IoU constraints
    r1 = ((h + w) + np.sqrt((h + w) ** 2 - 4 * w * h * (1 - mo) / (1 + mo))) / 2
    r2 = (2 * (h + w) + np.sqrt((2 * (h + w)) ** 2 - 16 * (1 - mo) * w * h)) / 2
    a, b, c = 4 * mo, -2 * mo * (h + w), (mo - 1) * w * h
    r3 = (b + np.sqrt(b ** 2 - 4 * a * c)) / 2        # CenterNet reference form (known quirk: no /(2a)); written from the paper's repo
    return np.floor(np.maximum(np.minimum(np.minimum(r1, r2), r3), 0))


res = {}
for k, p in SETS.items():
    z = np.load(p, mmap_mode="r"); o = np.asarray(z["objs"])
    h, w = o[:, 3] - o[:, 1] + 1.0, o[:, 4] - o[:, 2] + 1.0
    rad = radius(h, w)
    offr, offd = ((o[:, 1] + o[:, 3]) / 2) % 1, ((o[:, 2] + o[:, 4]) / 2) % 1
    res[k] = {["pedestrian", "cyclist", "car"][c]: {"n": int((o[:, 0] == c).sum()),
              "gauss_radius_median": float(np.median(rad[o[:, 0] == c])), "gauss_radius_mean": float(rad[o[:, 0] == c].mean()),
              "pct_radius0": float(100 * (rad[o[:, 0] == c] == 0).mean()),
              "pct_halfcell_offset_r": float(100 * (offr[o[:, 0] == c] > 0).mean()), "pct_halfcell_offset_d": float(100 * (offd[o[:, 0] == c] > 0).mean())}
              for c in range(3)}
    print(k, {c: (v["gauss_radius_median"], round(v["gauss_radius_mean"], 2), round(v["pct_radius0"]), round(v["pct_halfcell_offset_r"]), round(v["pct_halfcell_offset_d"])) for c, v in res[k].items()})
# cross-check the radius formula against the original implementation (black box)
import sys, torch; sys.path.insert(0, "/truenas/home/arigra/permuter/ariGranevich/realness")
from src.rd_detector import gaussian_radius
hh, ww = np.random.default_rng(0).integers(1, 40, (2, 1000)).astype(float)
orig = gaussian_radius(torch.tensor(hh), torch.tensor(ww)).clamp_min(0).floor().numpy()
print("radius formula: audit vs original identical on 1000 random boxes:", bool((orig == radius(hh, ww)).all()),
      "max |diff|", float(np.abs(orig - radius(hh, ww)).max()))
(Path(__file__).resolve().parents[1] / "out/a7_targets.json").write_text(json.dumps(res, indent=1))
