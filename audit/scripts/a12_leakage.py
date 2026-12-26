"""AUDIT A12: (1) exact duplicate frames between real train and val caches (hash of every frame);
(2) real_nN subsets: recordings, official split, and the mean/std of their own frames vs the full-train stats used to
standardise every synthetic set (rd_synth.real_input_stats); (3) real_nN info: does any window come from val/test?"""
import json, hashlib
from pathlib import Path
import numpy as np
REPO = Path("/truenas/home/arigra/permuter/ariGranevich/realness"); A = REPO / "audit"
CAR = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/real data/Carrada")
DIT = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada/dit_gen")
ref = json.loads((CAR / "data_seq_ref.json").read_text())
res = {}
H = {}
for s in ("train", "val"):
    rd = np.load(REPO / f"data/rd_gate/cache/carrada_{s}.npz", mmap_mode="r")["rd"]
    H[s] = {hashlib.md5(np.ascontiguousarray(rd[i]).tobytes()).hexdigest() for i in range(len(rd))}
    res[f"{s}_frames"] = len(rd); res[f"{s}_unique_frames"] = len(H[s])
res["train_val_identical_frames"] = len(H["train"] & H["val"])
tr = np.load(REPO / "data/rd_gate/cache/carrada_train.npz", mmap_mode="r")
full_mu, full_sd = float(tr["rd"].mean()), float(tr["rd"].std())
keys = [k.split("/") for k in tr["keys"]]; sidx = tr["sample_idx"]
res["full_train_mean_std"] = [full_mu, full_sd]
for n in (25, 50, 100, 250):
    info = json.loads((DIT / f"real_n{n}/rd_task/info.json").read_text())
    w = info["windows"]; recs = sorted({r for r, _ in w})
    splits = sorted({ref[r]["split"] for r in recs})
    z = np.load(DIT / f"real_n{n}/rd_task/train.npz", mmap_mode="r")
    mu, sd = float(z["rd"].mean()), float(z["rd"].std())
    res[f"real_n{n}"] = {"windows": len(w), "recordings": len(recs), "official_splits": splits, "frames_mean_std": [mu, sd],
                         "mean_shift_in_full_sd": (mu - full_mu) / full_sd, "sd_ratio": sd / full_sd,
                         "nested_in_next": None}
prev = None
for n in (25, 50, 100, 250):
    cur = {tuple(x) for x in json.loads((DIT / f"real_n{n}/rd_task/info.json").read_text())["windows"]}
    if prev is not None: res[f"real_n{n}"]["contains_previous_subset"] = prev <= cur
    prev = cur
(A / "out/a12_leakage.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
