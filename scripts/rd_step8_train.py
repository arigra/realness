"""Step 8 (docs/notes/rd_step8_prereg.md): step 2's training run, unchanged, on the step-8 set (src/rd_step8.py). As
scripts/rd_step7_train.py: scripts/rd_truth_train.py's main() as is, the source registry pointed at src/rd_step8.py,
outputs in data/rd_step8/ and results/rd_step8/. Never loads test.

    python scripts/rd_step8_train.py --source real_bg_simobj --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_truth_train as T  # noqa: E402
from src import rd_step8  # noqa: E402

T.OUT, T.RDCache, T.build = rd_step8.OUT, rd_step8.RDCache, rd_step8.build
T.SOURCES = tuple(rd_step8.OUT)
T.RUNS = REPO / "data" / "rd_step8" / "runs"
T.RESULTS = REPO / "results" / "rd_step8"

if __name__ == "__main__":
    T.main()
