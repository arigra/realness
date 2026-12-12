"""Step 7 check (docs/notes/rd_step7_prereg.md): scripts/rd_step6_diagnose.py (real val objects found at all, and what
the model calls them) for the step-7 runs, final checkpoints, plus real_scene_patch_all's 10% checkpoint.
Never test.  -> results/rd_step7/diag/found.json

    python scripts/rd_step7_diagnose.py
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_step6_diagnose as G  # noqa: E402

RUNS = REPO / "data/rd_step7/runs"
G.OUT = REPO / "results/rd_step7/diag"
G.MODELS = {"real_scene_simobj": RUNS / f"real_scene_simobj_{G.RUN}/final.pt",
            "real_scene_patch_all": RUNS / f"real_scene_patch_all_{G.RUN}/final.pt",
            "real_scene_patch_all, 10% checkpoint": RUNS / f"real_scene_patch_all_{G.RUN}/ckpt_010.pt"}

if __name__ == "__main__":
    G.main()
