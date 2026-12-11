"""Step 7, real scenes with simulated objects or all-real patches (docs/notes/rd_step7_prereg.md): step 2's training run, unchanged, on a step-7 set
(src/rd_step7.py). As scripts/rd_swap_train.py: scripts/rd_truth_train.py's main() as is, the source registry
pointed at src/rd_step7.py, outputs in data/rd_step7/ and results/rd_step7/. Never loads test.

    python scripts/rd_step7_train.py --source real_scene_patch_all --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_truth_train as T  # noqa: E402
from src import rd_step7  # noqa: E402

T.OUT, T.RDCache, T.build = rd_step7.OUT, rd_step7.RDCache, rd_step7.build
T.SOURCES = tuple(rd_step7.OUT)
T.RUNS = REPO / "data" / "rd_step7" / "runs"
T.RESULTS = REPO / "results" / "rd_step7"

if __name__ == "__main__":
    T.main()
