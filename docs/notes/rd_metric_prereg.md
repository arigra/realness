# Footprint realism metric v1 (pre-registration)

Written 2026-12-07 on Ari's instructions.
- **Already computed:** the footprints (`scripts/rd_footprints.py`) and the real half-vs-half distances below.
- **Not yet computed:** the metric, and any correlation between it and a truth score.
- **Known when this was written:** the truth scores and the earlier FID / KID / domain-classifier correlations, on 16 sets (`results/rd_realism/vs_truth.json`).

## Inputs
- **Data:** the RD-task training samples each detector sees: maps normalised to the real input's mean/std, a sample = frames t−4..t, labels at t.
- **Real reference:** the real CARRADA training split only; never val or test.
- **Properties:** 6 per class (pedestrian, cyclist, car), defined in `scripts/rd_footprints.py` (commit with this note).

| property | unit | per |
|---|---|---|
| range extent | cells | object |
| Doppler extent | cells | object |
| peak SNR over local noise | input units | object |
| frame-to-frame change of the RD patch over the 5 frames | input units | object |
| range position | box-centre row | object |
| objects per frame of the class | count, zeros included | sample |

Peak SNR: box max − median of the ring (box + 10 cells, minus box + 2).

## Metric v1 (fixed now; no weight is fitted on any truth score)
For a synthetic set S, class c and property p:

  d(S, c, p) = W1(S_cp, Real_cp) / W1(A_cp, B_cp)

- **W1** is the 1-D Wasserstein-1 distance between the empirical distributions (`scipy.stats.wasserstein_distance`, unweighted samples).
- **Real** is the whole real training split.
- **A and B** are its two halves by sequence (18 sequences sorted by name; A = every other one from the first, 9 each), as in `scripts/rd_realism.py`.

  **footprint_v1(S) = mean over c of [ mean over p of d(S, c, p) ]**

- Higher = less real.
- **Equal weights:** 6 properties and 3 classes, no floor, no clipping, no log.
- **Empty class:** if S has no object of a class, its 5 object properties for that class are undefined. The class mean then uses objects-per-frame only, and this is flagged. No current set has an empty class.
- **Denominators** W1(A, B), computed before this note (none is zero):

| class | range extent | Doppler extent | peak SNR | frame change | range position | objects / frame |
|---|---|---|---|---|---|---|
| pedestrian | 1.323 | 0.969 | 0.0137 | 0.0035 | 12.84 | 0.098 |
| cyclist | 1.092 | 1.038 | 0.0133 | 0.0037 | 18.45 | 0.074 |
| car | 0.591 | 1.698 | 0.0076 | 0.0029 | 10.75 | 0.039 |

- **Floor row:** "real_half_B vs real" is reported as the metric's floor. It is not exactly 1, because B is part of Real.

## Evaluation (after the metric is computed)
- **Sets:** every synthetic set with a finished real-val run.
  - reference sets: coherent, tuned, spec, blobs
  - one-way swaps: 6
  - reverse swaps: 6
  - engine sets: 3 step-4c + 4 step-4d (as their runs finish)
- **Truth:** real-val primary at seed 1. Variant: the mean over all available seeds per set (coherent and tuned 3; eng_objects, eng_temporal and eng_noise 2 when finished).
- **Statistic:** Spearman rho (two-sided p) between each realism score and truth. A score that predicts truth has a negative rho, since higher = less real for every score.
- **Scores compared:**
  - footprint_v1
  - its per-class and per-property components (reported, not selected)
  - FID and KID (Inception and radar features)
  - the domain classifier AUC
- **Groupings:**
  - all sets
  - leave-one-family-out: drop the reference / one-way / reverse / engine family in turn
- **FID / KID / AUC coverage:** they exist only for the 16 step-2 and step-4 sets; the engine sets were never scored (that needs the GPU). So the head-to-head comparison uses the sets every score has. footprint_v1 is also reported on all sets.
- **Known caveat:** the domain AUC is 1.0 for every synthetic set, so its rho is computed on ties and float noise. It is reported, not interpreted.
- **Outputs:**
  - a table (`results/rd_metric/footprint_v1.json`)
  - a scatter figure of truth against each score, coloured by family (`results/rd_metric/footprint_v1_vs_truth.png`)
- **No decision rule:** v1 is a first, unfitted metric. Changes after seeing its correlations would be v2 and pre-registered separately.
