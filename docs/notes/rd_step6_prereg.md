# RD study step 6: real scenes + real car and cyclist patches (pre-registration)

Written 2026-12-11 on Ari's instructions, **before any build or run**. Code: `src/rd_step6.py`, `scripts/rd_step6_train.py`, job `~/jobs/rd_step6_real_scene_patch.sh`.

## Why
Ari's step-5 conclusion (`rd_step5_prereg.md`, checks): cars are not found because they sit at the wrong ranges and speeds, not because of how they look. This run tests that, with one change of each kind together:
- **Real scenes:** the object classes, ranges and Doppler come from real train labels.
- **Real appearance:** the cars and cyclists are real train patches.

## The run: `real_scene_patch` (coherent simulator, 1 seed, same protocol)
**Scenes.** As the step-4 "scenes" swap (`rd_swaps.swap_simulator("scenes")`, `_from_label`). Each sequence starts from one real frame's labelled objects (at most 8): class, range and Doppler, with coherent's object models placed there. Azimuth, speed (at least the radial one), side and RCS are drawn as coherent draws them. Objects with no safe trajectory are dropped (coherent's rule).

**One deviation from the swap:** the frames come from the **gate's real CARRADA train split** (`RDSplit("carrada", "train")`: 8,016 samples' frame t, 46% empty), as Ari asked ("from real TRAIN labels"). The swap's table (`results/tuning/carrada.json`, 400 frames) came from an older cache, `data/carrada_seq_n50`, not this split.

Check on 60 sequences: each real car keeps its Doppler bin, and its range comes out about 3% shorter (the label is the power centroid). 2 of 25 scene cars were dropped by the safety rule.

**Appearance.** Every car and every cyclist is removed from the render and replaced by a real train track of its class, exactly as `real_car_patch` / `real_cyc_patch` (step 5: windows, matching, paste, real boxes). Pedestrians and the background are coherent's.

**Job.** It builds its own set with the committed code, then trains and evaluates like the truth runs: real val at every 10% checkpoint, final checkpoint scored, never test. It prints the final primary and per-class AP.

## Prediction (Ari, 2026-12-11, before any run)
**Car AP rises well above 0.08.**

- **Scoring** (my operationalisation, fixed now): car AP (per-class primary, centre AP averaged over radii 1/2/4) > 0.08 + 0.042 = **0.122** confirms.
- **For reference:** car AP was 0.059 for the coherent mean, 0.084 for swap_scenes (real-ish scenes, simulated cars), 0.067 for real_car_patch (simulated scenes, real cars) and 0.082 for car_fixed.
- **Also reported:** primary, pedestrian and cyclist AP, and real-val cars found at all (`scripts/rd_step5_diagnose.py`'s definition).

## Caveats
1. **Close cars stay rare.** Coherent's safety rule drops objects that would come within 2 m plus their body radius, so real scenes with very close objects lose them. Real train has 14% of car labels within 6 m; swap_scenes has 4%.
2. **The pasted classes get real-annotation boxes;** pedestrians keep the simulator's box rule (step 5, caveat 2).
3. **The real patch pool is small:** 28 car and 11 cyclist instances (step 5).
4. **One seed.** Car AP is seed-sensitive (.040–.105 within a 2-seed piece in step 4d).
