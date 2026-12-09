# Footprint realism metric v2 (pre-registration)

Written 2026-12-07 on Ari's instructions, **before any step-4d result exists**:
- the 4 new 4d sets (eng_obj_ped, eng_obj_cyc, eng_obj_car, eng_temporal_noise) are built, and none has a run
- the seed-2 runs are not finished (eng_objects s2 is training in the session, eng_temporal s2 is queued after it, eng_noise s2 is in the batch chain)

Code: `scripts/rd_metric_v2.py`, committed with this note.

## What was looked at before this note
- **v1 and its correlations** (`results/rd_metric/footprint_v1.json`; rd_metric_prereg.md), and FID / KID / domain classifier vs truth on 16 sets
- **Real data only, to choose the region threshold.** On a tenth of the real training samples (every 10th), with no synthetic set and no truth score, three thresholds were compared:
  - cells > floor + 3σ (σ = 1.4826·MAD of the ring): the region fills the search window (median pedestrian range extent 25 of about 25 rows), so it measures the background, not the object
  - floor + 5σ / 8σ: unstable, from mostly-window-sized regions to single cells
  - **floor + half the peak's height above the floor (chosen):** median region (range × Doppler cells) pedestrian 13 × 5, cyclist 7 × 4, car 7 × 4

**Deviation from the instruction's wording.** Ari asked for "cells above the local noise floor". This note uses cells above half the object's peak height above the local floor, because the σ thresholds failed as described. Ari can override this before the 4d results: recomputing is CPU-only and takes minutes.

## Inputs
- **Data:** the RD-task training samples each detector sees: maps normalised to the real input's mean/std, a sample = frames t−4..t, labels at t. Never val or test.
- **Real reference:** the real CARRADA training split.
- **Halves A and B:** by sequence, as in v1. The 18 sequences are sorted by name; A = every other one from the first.

## Footprints, from the signal
For each labelled object in frame t, the label box [r1, d1, r2, d2] only **locates** the object:
- **window:** the box grown by 10 cells on each side (range clipped, Doppler circular)
- **local floor:** the median of the ring = the window minus the box grown by 2 (as v1)
- **seed:** the maximum cell of frame t inside the box
- **region:** the 8-connected component, inside the window, of cells > floor + 0.5·(seed − floor) that contains the seed

| property | definition |
|---|---|
| range extent | number of distinct range rows in the region |
| Doppler extent | number of distinct Doppler columns in the region |
| peak SNR | region max − floor (input units) |
| frame-to-frame change | mean over the 4 consecutive pairs of frames t−4..t of the mean \|x_k − x_(k−1)\| over the region's cells (frame t's region, held fixed) |

- **Diagnostic, not in the metric:** the share of regions cut off by the window edge. On the real tenth: pedestrian 50%, cyclist 32%, car 7%, mostly along range. The same window applies to every set, so the extents are compared as censored values.
- **Not in v2:** v1's range position and objects per frame. They are not signal footprints.

## Metric v2 (fixed now; nothing is fitted on any truth score)
For set S, class c, property p (4 properties):

  d(S, c, p) = W1(S_cp, Real_cp) / W1(A_cp, B_cp)

  **v2_class(S, c) = max over p of d(S, c, p)**, the worst property, with its name reported

  **footprint_v2(S) = mean over the 3 classes of v2_class(S, c)**

- Higher = less real.
- No weights, floor, clipping or log.
- **Empty class:** a set with no object of a class has v2_class undefined for it, and this is flagged. No current set has one.
- **Floor row:** "real_half_B vs real".

## Evaluation
- **Report:**
  - per set: footprint_v2, the three v2_class values and each class's worst property
  - Spearman vs truth, set up as in v1: real-val primary at seed 1, and the seed mean; all sets and leave-one-family-out; footprint_v2 next to FID / KID / domain AUC on the sets that have all of them
- **Outputs:** `results/rd_metric/footprint_v2.json` and `results/rd_metric/footprint_v2_vs_truth.png`.
- **No decision rule.** v2 is compared with v1 and the other scores, not selected on them.

## Predictions for the 4 new 4d sets
After this note is committed:
1. footprint_v2 is computed on all existing sets, including the 4 built 4d sets.
2. Its predicted ranking of the 4 is written below and committed **before** any of their runs finishes.

- **Prediction rule** (fixed now): a lower footprint_v2 (more real) predicts a higher real-val primary (seed 1).
- **Secondary:** per class, a lower v2_class predicts a higher AP for that class.
- **Scoring:** the number of correctly ordered pairs out of 6 (and Spearman, n = 4). Reported, no pass/fail.

### Ranking (computed 2026-12-07 ~14:30, before any 4d run finished; `results/rd_metric/v2_predictions_4d.json`)

| set | footprint_v2 | pedestrian | cyclist | car |
|---|---|---|---|---|
| eng_temporal_noise | **5.25** | 3.05 | 3.44 | 9.25 |
| eng_obj_car | 5.46 | 2.88 | 3.52 | 9.97 |
| eng_obj_ped | 5.49 | 3.60 | 3.46 | 9.41 |
| eng_obj_cyc | 5.67 | 2.88 | 4.73 | 9.41 |

For comparison, with truth already known: coherent 5.24, eng_objects 6.11.

- **Predicted primary (highest first):** eng_temporal_noise > eng_obj_car > eng_obj_ped > eng_obj_cyc
- **Predicted pedestrian AP:** eng_obj_cyc ≈ eng_obj_car > eng_temporal_noise > eng_obj_ped
- **Predicted cyclist AP:** eng_temporal_noise > eng_obj_ped > eng_obj_car > eng_obj_cyc
- **Predicted car AP:** eng_temporal_noise > eng_obj_ped ≈ eng_obj_cyc > eng_obj_car

**Near-ties** (difference < 0.05) are weak orderings, scored as written but flagged:
- primary: eng_obj_car vs eng_obj_ped (0.03)
- pedestrian AP: eng_obj_cyc vs eng_obj_car (0.003)
- cyclist AP: eng_temporal_noise vs eng_obj_ped (0.02)
- car AP: eng_obj_ped vs eng_obj_cyc (0.003)

v2's ranking disagrees with Ari's 4d prediction:
- Ari: eng_obj_ped carries most of the eng_objects drop.
- v2: eng_obj_ped is middle of the four; it does rank its pedestrian component the worst.

## Predictions scored (2026-12-09, after the 4d runs)
Real-val, seed 1: eng_obj_cyc 0.1575 > eng_temporal_noise 0.1452 > eng_obj_car 0.1443 > eng_obj_ped 0.0727.

| ranking | pairs correct of 6 | note |
|---|---|---|
| primary | 3 | Spearman −0.2 (n = 4); eng_obj_cyc predicted last, actually first |
| pedestrian AP | 5 | correctly ranks eng_obj_ped worst |
| cyclist AP | 5 | only miss: eng_obj_ped vs eng_obj_car, .078 vs .082 |
| car AP | 0 | fully reversed; car AP is seed-sensitive (rd_engine_prereg.md, step 4d) |

- **Per-class components:** they rank their own class's AP well on the pedestrian and cyclist classes.
- **The class mean:** it does not predict the primary, at chance on 4 sets.
