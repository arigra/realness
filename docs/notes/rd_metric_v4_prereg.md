# Metric v4: one-directional situation coverage (pre-registration)

Written and committed before any v4 number is computed. CPU only, no training, training labels only (never val
or test).

## Definition
- **Real objects:** every labelled object of every sample (frame t) in the real CARRADA training split, RD-task labels,
  box [r1, d1, r2, d2] inclusive.
  - range = box-centre row × 0.195 m
  - radial speed = ((d1 + d2)/2 − 32) × 0.42 m/s, signed (positive = approaching)
- **Synthetic objects:** the same quantities from each set's training cache (train.npz labels).
- **Covered:** a real object is covered if the synthetic set has at least one object of the **same class** with
  |Δrange| ≤ 2 m **and** |Δspeed| ≤ 1 m/s.
- **Coverage per class** = the share of real objects of that class that are covered.
- **Score** = the mean over pedestrian, cyclist and car.
- **One-directional:** synthetic objects that match no real object do not count.
- **v4a:** labels only (class, range, speed).
- **v4b:** v4a, and the match must also have a footprint within ±50% of the real object's, measured as in v1
  (scripts/rd_footprints.py):
  - range extent r2 − r1 + 1 cells, within [0.5, 1.5] × the real object's;
  - Doppler extent d2 − d1 + 1 cells, within [0.5, 1.5] × the real object's.
  - Both conditions must hold for the same synthetic object as the range/speed match.

## Thresholds
- **Main tolerance:** 2 m and 1 m/s.
- **Sensitivity check:** 1 m / 0.5 m/s, 2 m / 1 m/s and 4 m / 2 m/s. The footprint tolerance stays at ±50%.

## Sets
Every synthetic set with a truth-test score on real val (final checkpoint, primary = class-mean centre AP over radii
1/2/4). Where a set has several seeds, the truth score is their mean. v4 depends only on the set's labels, not on the
seed.

| family | sets |
|---|---|
| reference | coherent, tuned, spec, blobs |
| one-way | swap_* (6) |
| reverse | rev_* (6) |
| engine | eng_* (7) |
| step5 | real_car_patch, real_cyc_patch, car_fixed, cyc_fixed |
| real-scene (steps 6–8) | real_scene_patch, real_scene_simobj, real_scene_patch_all, real_bg_simobj |
| generative | gen_real_scenes, gen_n25, gen_n50, gen_n100, gen_n250 (gen-only arms) |

- The fine-tune arms a/b/c of the data-size curve are excluded, because they are not trained on one synthetic set.
- **Real floor (reported, not scored):** real half B's coverage of real half A's objects. The halves are split by
  sequence, as in v1.

## Reported
- Spearman ρ, with p-values, between v4a and the truth score, and between v4b and the truth score:
  - over all sets;
  - over the sets that also have FID (reference, one-way, reverse, engine), next to FID's ρ on the same sets.
- The same with each family left out in turn.
- Per-class coverage for the real floor, coherent, tuned and gen_real_scenes.
- The sensitivity check at the three tolerances.
- A scatter plot of score vs truth test, saved as a PNG.

## Pass rule
A score (v4a or v4b, each judged on its own) passes if **both** hold:
- ρ ≥ 0.6 over all sets at the main tolerance (2 m / 1 m/s);
- ρ > 0 with every family left out in turn, at the main tolerance.
