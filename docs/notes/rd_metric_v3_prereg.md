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

## Results (computed 2026-12-11, after the commit above; `results/rd_metric/footprint_v3.json`, `footprint_v3_vs_truth.png`)
Spearman rho (p). v3 and the predicted class scores should be **positive**; FID should be **negative**.

| sets | v3 vs primary | ped pred vs ped AP | cyc pred vs cyc AP | car pred vs car AP | FID (Inception) vs primary |
|---|---|---|---|---|---|
| all 27 | +0.35 (.08) | **+0.58 (.001)** | **−0.43 (.02)** | −0.26 (.19) | n/a |
| 23 with FID | **+0.46 (.03)** | **+0.60 (.002)** | −0.35 (.10) | **−0.47 (.02)** | +0.22 (.32) |
| 23 with FID, without reverse | +0.38 (.14) | +0.50 (.04) | −0.07 | −0.16 | −0.10 |

- **v3 ranks the sets better than FID,** but weakly, and only through the pedestrian class.
- **For cyclists and cars, v3's predicted scores go the wrong way.** The sets it calls most real for those classes have the lowest cyclist and car AP. The reverse sets (old-simulator pieces) are judged least real for cars and cyclists but have the highest cyclist AP.

**The scene terms are almost never a class's worst term.** In the per-term table they are the worst only for cyclist radial velocity in swap_strength and swap_snr, so v3 ≈ v2 with a class mean of 1 / worst. The reason is the normaliser: real CARRADA's two halves by sequence differ a lot in where objects sit.

| class | term | W1(half A, half B) | W1(coherent, real) | d for coherent |
|---|---|---|---|---|
| car | range | 10.8 cells (medians 104 vs 93) | 22.0 | 2.05 |
| car | radial velocity | **5.0 m/s (medians +3.4 vs −3.6)** | 1.35 | **0.27** |
| cyclist | range | 18.5 cells | 37.5 | 2.03 |
| cyclist | radial velocity | 0.70 m/s | 2.08 | 2.98 |

- **Car radial velocity:** coherent's distance is smaller than the gap between real's own halves. One half of real's 18 training sequences has mostly approaching cars, the other mostly receding ones.
- **So, measured against real's own sequence-to-sequence spread, coherent's car positions and speeds are not unusual,** while its car appearance terms (range extent 9.4, peak SNR 7.7) are far outside it.
