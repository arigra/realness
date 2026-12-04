"""Step 4, one-way swaps (docs/notes/rd_swap_prereg.md): step 2's training run, unchanged, on a swap set.

Runs scripts/rd_truth_train.py's main() as is (same recipe from results/rd_gate/selected.json, same loop, real-val
scoring at every 10% checkpoint, never test), with the synthetic source registry pointed at src/rd_swaps.py and the
outputs in data/rd_swap/ and results/rd_swap/ instead of the step-2 folders.

    python scripts/rd_swap_train.py --source swap_scenes --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_truth_train as T  # noqa: E402
from src import rd_swaps  # noqa: E402

T.OUT, T.RDCache, T.build = rd_swaps.OUT, rd_swaps.RDCache, rd_swaps.build
T.SOURCES = tuple(rd_swaps.OUT)
T.RUNS = REPO / "data" / "rd_swap" / "runs"
T.RESULTS = REPO / "results" / "rd_swap"

if __name__ == "__main__":
    T.main()
