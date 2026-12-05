"""Step 4c, engine sub-swaps (docs/notes/rd_engine_prereg.md): step 2's training run, unchanged, on an engine set
(src/rd_engine.py). As scripts/rd_swap_train.py: scripts/rd_truth_train.py's main() as is, the source registry
pointed at src/rd_engine.py, outputs in data/rd_swap/ and results/rd_swap/ (run names eng_*). Never loads test.

    python scripts/rd_engine_train.py --source eng_temporal --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_truth_train as T  # noqa: E402
from src import rd_engine  # noqa: E402

T.OUT, T.RDCache, T.build = rd_engine.OUT, rd_engine.RDCache, rd_engine.build
T.SOURCES = tuple(rd_engine.OUT)
T.RUNS = REPO / "data" / "rd_swap" / "runs"
T.RESULTS = REPO / "results" / "rd_swap"

if __name__ == "__main__":
    T.main()
