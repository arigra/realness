"""Step 5, car and cyclist models (docs/notes/rd_step5_prereg.md): step 2's training run, unchanged, on a step-5 set
(src/rd_step5.py). As scripts/rd_swap_train.py: scripts/rd_truth_train.py's main() as is, the source registry
pointed at src/rd_step5.py, outputs in data/rd_step5/ and results/rd_step5/. Never loads test.

    python scripts/rd_step5_train.py --source real_car_patch --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_truth_train as T  # noqa: E402
from src import rd_step5  # noqa: E402

T.OUT, T.RDCache, T.build = rd_step5.OUT, rd_step5.RDCache, rd_step5.build
T.SOURCES = tuple(rd_step5.OUT)
T.RUNS = REPO / "data" / "rd_step5" / "runs"
T.RESULTS = REPO / "results" / "rd_step5"

if __name__ == "__main__":
    T.main()
