"""Step 6, real scenes + real car and cyclist patches (docs/notes/rd_step6_prereg.md): step 2's training run, unchanged, on a step-6 set
(src/rd_step6.py). As scripts/rd_swap_train.py: scripts/rd_truth_train.py's main() as is, the source registry
pointed at src/rd_step6.py, outputs in data/rd_step6/ and results/rd_step6/. Never loads test.

    python scripts/rd_step6_train.py --source real_scene_patch --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_truth_train as T  # noqa: E402
from src import rd_step6  # noqa: E402

T.OUT, T.RDCache, T.build = rd_step6.OUT, rd_step6.RDCache, rd_step6.build
T.SOURCES = tuple(rd_step6.OUT)
T.RUNS = REPO / "data" / "rd_step6" / "runs"
T.RESULTS = REPO / "results" / "rd_step6"

if __name__ == "__main__":
    T.main()
