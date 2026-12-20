"""gen_real_scenes truth run (docs/notes/rd_gen_real_scenes_prereg.md): scripts/rd_truth_train.py's main() as is, on the
DiT-generated set (scripts/rd_gen_real_scenes.py). Real val at every 10% checkpoint (5,000 steps), appended to
results/rd_gen/runs/<name>/curve.jsonl as each comes in. Never loads test.

    python scripts/rd_gen_train.py --source gen_real_scenes --seed 1
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.rd_gen_real_scenes as G  # noqa: E402
import scripts.rd_truth_train as T  # noqa: E402

T.OUT, T.RDCache, T.build = G.OUT, G.RDCache, G.build
T.SOURCES = tuple(G.OUT)
T.RUNS = REPO / "data" / "rd_gen" / "runs"
T.RESULTS = REPO / "results" / "rd_gen"

if __name__ == "__main__":
    T.main()
