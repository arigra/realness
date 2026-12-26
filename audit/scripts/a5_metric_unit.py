"""AUDIT A5: analytic unit tests for the independent metric AND the original src/rd_metric.evaluate (black box)."""
import sys, json
from pathlib import Path
import numpy as np
REPO = Path("/truenas/home/arigra/permuter/ariGranevich/realness")
sys.path.insert(0, str(REPO / "audit/scripts")); sys.path.insert(0, str(REPO))
from audit_metric import class_ap, primary
from src.rd_metric import evaluate          # ONLY as black box under test

def det(c, s, r, d): return [c, s, r, d, r - 1, d - 1, r + 1, d + 1]
def gt(c, r, d): return [c, r - 1, d - 1, r + 1, d + 1]
cases = []
# 1 perfect: AP 1
cases.append(("perfect", [np.array([det(0, .9, 10, 10)])], [np.array([gt(0, 10, 10)])], {(r, 0): 1.0 for r in (1, 2, 4)}))
# 2 shifted by 1.5 cells: miss at r=1, hit at r=2,4
cases.append(("shift1.5", [np.array([det(0, .9, 11.5, 10)])], [np.array([gt(0, 10, 10)])], {(1, 0): 0.0, (2, 0): 1.0, (4, 0): 1.0}))
# 3 class swap: AP 0
cases.append(("classswap", [np.array([det(1, .9, 10, 10)])], [np.array([gt(0, 10, 10)])], {(r, 0): 0.0 for r in (1, 2, 4)}))
# 4 duplicate detection: TP then FP -> P-R: (1,1),(0.5,1) -> AP 1
cases.append(("duplicate", [np.array([det(0, .9, 10, 10), det(0, .8, 10, 10.5)])], [np.array([gt(0, 10, 10)])], {(r, 0): 1.0 for r in (1, 2, 4)}))
# 5 FP ranked above TP: precision at recall 1 = 1/2 -> AP 0.5
cases.append(("fp_first", [np.array([det(0, .9, 50, 50), det(0, .8, 10, 10)])], [np.array([gt(0, 10, 10)])], {(r, 0): 0.5 for r in (1, 2, 4)}))
# 6 two GTs, one found, empty frame with FP of lower score: AP = 0.5 (recall .5 at precision 1)
cases.append(("half", [np.array([det(0, .9, 10, 10)]), np.array([det(0, .1, 100, 30)]), np.zeros((0, 8))],
              [np.array([gt(0, 10, 10)]), np.zeros((0, 5)), np.array([gt(0, 200, 20)])], {(r, 0): 0.5 for r in (1, 2, 4)}))
# 7 Doppler wrap: det at d=0.2, gt centre at 63 -> euclid 62.8 (miss); circular 1.2
cases.append(("wrap", [np.array([det(0, .9, 10, 0.2)])], [np.array([[0, 9, 62, 11, 64]])], {(1, 0): 0.0, (2, 0): 0.0, (4, 0): 0.0}))
# 8 nearest-unmatched vs nearest-any: two GT 1.5 cells apart; dets on GT A (0.9) and between (0.8, 0.9 cells from B, 0.6 from A)
cases.append(("crowd", [np.array([det(0, .9, 10, 10), det(0, .8, 10.6, 10)])], [np.array([gt(0, 10, 10), gt(0, 11.5, 10)])], {(1, 0): 1.0, (2, 0): 1.0, (4, 0): 1.0}))
res = []
for name, D, G, exp in cases:
    for (r, c), e in exp.items():
        mine = class_ap(D, G, c, r)[0]
        mine_any = class_ap(D, G, c, r, match="nearest_any")[0]
        ev = evaluate([np.asarray(x, float).reshape(-1, 8) for x in D], [np.asarray(x).reshape(-1, 5).astype(np.int64) if len(x) else np.zeros((0, 5), np.int64) for x in G], ("pedestrian", "cyclist", "car"))
        theirs = ev.get(f"centre_ap@{r}/pedestrian")
        res.append({"case": name, "r": r, "expected": e, "audit": mine, "audit_nearest_any": mine_any, "original": theirs})
        flag = "" if abs(mine - e) < 1e-9 and theirs is not None and abs(theirs - e) < 1e-9 else "  <-- DIFF"
        print(f"{name:10s} r={r} expected={e:.3f} audit={mine:.3f} audit_any={mine_any:.3f} original={theirs}{flag}")
# missing class handling: no cyclist GT at all
ev = evaluate([np.array([det(0, .9, 10, 10)], float)], [np.array([gt(0, 10, 10)], np.int64)], ("pedestrian", "cyclist", "car"))
print("missing-class handling original:", {k: v for k, v in ev.items() if k.startswith("centre_ap@1")})
print("audit primary:", primary([np.array([det(0, .9, 10, 10)])], [np.array([gt(0, 10, 10)])]))
json.dump(res, open(REPO / "audit/out/a5_metric_unit.json", "w"), indent=1)
