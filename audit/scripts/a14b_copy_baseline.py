"""AUDIT A14b: baselines for A14's copy check (whole-map Pearson r of a generated frame vs its source real frame).
Real-vs-real: (i) the same frame (=1), (ii) the frame 1 step earlier in the same window (temporal neighbour),
(iii) a random other train frame, (iv) a random frame of the same recording. If gen-vs-source r sits between (ii) and
(iii), the generator follows the scene without copying the source map pixel-for-pixel."""
import json
from pathlib import Path
import numpy as np
REPO = Path("/truenas/home/arigra/permuter/ariGranevich/realness"); A = REPO / "audit"
z = np.load(REPO / "data/rd_gate/cache/carrada_train.npz"); rd, si, keys = z["rd"], z["sample_idx"], z["keys"]
rec = np.array(["/".join(str(k).split("/")[-2:-1]) for k in keys]); rng = np.random.default_rng(0)
c = lambda a, b: float(np.corrcoef(rd[a].ravel(), rd[b].ravel())[0, 1])
idx = rng.choice(len(si), 1000, replace=False); nb, rnd, same = [], [], []
for i in idx:
    nb.append(c(si[i], si[i] - 1)); rnd.append(c(si[i], si[rng.integers(len(si))]))
    j = np.flatnonzero(rec == rec[i]); same.append(c(si[i], si[rng.choice(j)]))
out = {k: {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
       for k, v in {"temporal_neighbour_t-1": nb, "random_train_frame": rnd, "random_same_recording": same}.items()}
print(json.dumps(out, indent=1)); (A / "out/a14b_copy_baseline.json").write_text(json.dumps(out, indent=1))
