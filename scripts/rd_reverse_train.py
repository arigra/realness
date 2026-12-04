"""Step 4b, reverse swaps (docs/notes/rd_swap_prereg.md): step 2's training run, unchanged, on a reverse-swap set
(src/rd_reverse.py). As scripts/rd_swap_train.py: scripts/rd_truth_train.py's main() as is, the source registry
pointed at src/rd_reverse.py, outputs in data/rd_swap/ and results/rd_swap/ (run names rev_*). Never loads test.

    python scripts/rd_reverse_train.py --source rev_scenes --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_truth_train as T  # noqa: E402
from src import rd_reverse  # noqa: E402

T.OUT, T.RDCache, T.build = rd_reverse.OUT, rd_reverse.RDCache, rd_reverse.build
T.SOURCES = tuple(rd_reverse.OUT)
T.RUNS = REPO / "data" / "rd_swap" / "runs"
T.RESULTS = REPO / "results" / "rd_swap"

if __name__ == "__main__":
    T.main()
