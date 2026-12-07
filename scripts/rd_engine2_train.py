"""Step 4d, engine follow-ups (docs/notes/rd_engine_prereg.md): step 2's training run, unchanged, on a step-4d set
(src/rd_engine2.py). As scripts/rd_swap_train.py: scripts/rd_truth_train.py's main() as is, the source registry
pointed at src/rd_engine2.py, outputs in data/rd_swap/ and results/rd_swap/ (run names eng_*). Never loads test.

    python scripts/rd_engine2_train.py --source eng_obj_ped --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_truth_train as T  # noqa: E402
from src import rd_engine2  # noqa: E402

T.OUT, T.RDCache, T.build = rd_engine2.OUT, rd_engine2.RDCache, rd_engine2.build
T.SOURCES = tuple(rd_engine2.OUT)
T.RUNS = REPO / "data" / "rd_swap" / "runs"
T.RESULTS = REPO / "results" / "rd_swap"

if __name__ == "__main__":
    T.main()
