"""scripts/rd_realism.py's realism scores (Inception / radar-feature FID and KID, domain-classifier AUC, earlier
realism score; all against the REAL TRAINING split only) for the truth sets it did not cover: the DiT sets, the
transplant and recipe sets, and the step 5-8 sets. Same code, unchanged (imported); only the set loader is extended
and everything runs on the CPU (no GPU job).

Held-out split of the synthetic side (domain classifier): by sequence id as in rd_realism.py. Key formats differ per
set: "<src>/<round>/<recording>/<frame>" (DiT sets: sequence = round/recording), "<src>/<seq>/<t>" (simulators:
sequence = seq), "transplant_n<N>/<sample>" (no sequence id: held out by sample index, so its AUC is optimistic).

    python scripts/rd_realism_extra.py [--sets a,b]   -> results/rd_realism/<set>.json, summary.json
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_gen_real_scenes as G  # noqa: E402
import scripts.rd_gen_simscenes as GS  # noqa: E402
import scripts.rd_realism as R  # noqa: E402
import scripts.rd_recipe as RC  # noqa: E402
import scripts.rd_transplant as TP  # noqa: E402
from src import rd_step5, rd_step6, rd_step7, rd_step8  # noqa: E402

MODULES = {**{s: G for s in ("gen_real_scenes", "gen_n25", "gen_n50", "gen_n100", "gen_n250")},
           **{s: GS for s in ("gen_simscenes_n50", "gen_simscenes_n100")},
           **{s: TP for s in ("transplant_n25", "transplant_n100")},
           **{f"recipe_R{i}": RC for i in (1, 2, 3, 4)},
           **{s: rd_step5 for s in ("car_fixed", "cyc_fixed", "real_car_patch", "real_cyc_patch")},
           "real_scene_patch": rd_step6, "real_scene_simobj": rd_step7, "real_scene_patch_all": rd_step7,
           "real_bg_simobj": rd_step8}
_base = R.synthetic_pool


def synthetic_pool(name):
    if name not in MODULES:
        return _base(name)
    s = MODULES[name].RDCache(name, "train")
    parts = [str(k).split("/") for k in s.keys]
    seq = ["/".join(p[1:3]) if len(p) >= 4 else p[1] for p in parts]
    return R.Pool(s, seq)


if __name__ == "__main__":
    torch.set_num_threads(min(32, os.cpu_count()))
    R.dev = torch.device("cpu")
    R.synthetic_pool = synthetic_pool
    if "--sets" not in sys.argv:
        sys.argv += ["--sets", ",".join(MODULES)]
    R.main()
