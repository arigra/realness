# Footprint realism metric v3 (pre-registration)

Written 2026-12-11 on Ari's instructions, **before computing v3 or any of its correlations**. Code: `scripts/rd_metric_v3.py`, committed with this note.

## What is already known
- **Truth:** real-val primary and per-class AP for 27 sets (4 reference, 6 one-way, 6 reverse, 7 engine, 4 step 5).
- **v1 and v2 and their correlations** (`rd_metric_prereg.md`, `rd_metric_v2_prereg.md`).
- **FID / KID / domain classifier** for 23 sets; the step-5 sets have none.
- **The step-5 checks:** label range and velocity, coherent vs real (`rd_step5_prereg.md`). This is what motivates the scene terms.
- **Not computed for any set yet:** the scene terms below.

## Terms (per set S, class c; training samples only, never val or test)
**Appearance, v2's 4 terms, unchanged.** From the signal region around each labelled object (`scripts/rd_metric_v2.py`): range extent, Doppler extent, peak SNR, frame-to-frame change.

**Scene, 2 new terms,** per labelled object of frame t:
- **range:** box-centre row, in cells
- **radial velocity:** (box-centre Doppler − 32) × 0.42 m/s, **signed**, positive = towards the radar

"Radial speed" is taken as signed so that it also captures approaching vs receding, which the step-5 check found differs. This is my operationalisation, fixed now.

**Distance per term:** d(S, c, p) = W1(S_cp, Real_cp) / W1(A_cp, B_cp).
- Real is the real train split; A and B are its two halves by sequence, as v1 and v2.
- d = 1 means "as different as two halves of real".

## Metric v3 (fixed now; nothing is fitted)
- **worst_c(S)** = max over the 6 terms of d(S, c, p), the worst term as in v2.
- **Predicted class score** = 1 / worst_c(S). 1 = as close as real's two halves; larger distance → smaller. It predicts the class AP's **rank across sets**, not its value: no scale is fitted, so it is not in AP units.
- **v3(S)** = the mean over the 3 classes of the predicted class score, averaged like the truth score's class mean.
- **Direction:** higher v3 = more real = predicted higher primary.

## Evaluation
- **Sets:** every set with a seed-1 real-val result. Truth = that run's primary and per-class AP.
- **Spearman:**
  - v3 vs primary
  - each class's predicted score vs that class's AP
  - FID / KID (Inception and radar) and domain AUC vs primary
- **Groupings:**
  - all sets
  - the sets that have FID (no step 5)
  - leave-one-family-out: reference, one-way, reverse, engine, step 5
- **Direction:** a useful v3 has **positive** rho; FID / KID / AUC are useful with **negative** rho.
- **Also reported, not selected on:** each class's worst term and its appearance-worst and scene-worst parts.
- **Outputs:** `results/rd_metric/footprint_v3.json` and `results/rd_metric/footprint_v3_vs_truth.png`.
- **No decision rule.** A v4 would be pre-registered separately.
