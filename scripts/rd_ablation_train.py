"""Supervision ablation truth runs (docs/notes/supervision_ablation_prereg.md): scripts/rd_truth_train.py's main()
unchanged, the source registry pointed at src/rd_ablation.py (sets built from cached datasets only), outputs in
data/rd_ablation/ and results/rd_ablation/. Never loads test.

    python scripts/rd_ablation_train.py --source abl_E1 --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_truth_train as T  # noqa: E402
from src import rd_ablation  # noqa: E402

T.OUT, T.RDCache, T.build = rd_ablation.OUT, rd_ablation.RDCache, rd_ablation.build
T.SOURCES = tuple(rd_ablation.OUT)
T.RUNS = REPO / "data" / "rd_ablation" / "runs"
T.RESULTS = REPO / "results" / "rd_ablation"

if __name__ == "__main__":
    T.main()
