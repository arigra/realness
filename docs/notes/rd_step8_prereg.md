# RD study step 8: simulated objects on real backgrounds, and seeds 2 and 3 of step 7 (pre-registration)

Written 2026-12-12 on Ari's instructions, **before the full set is built and before any run**. Only small checks were made (below). Code: `src/rd_step8.py`, `scripts/rd_step8_train.py`, `scripts/rd_step8_check.py`. Job for all five runs: `~/jobs/rd_truth_step.sh <set> <seed>`.

## The runs (same protocol as every truth run)
1. **real_bg_simobj, seed 1** (new set): the simulator's own objects at real scenes, on real empty backgrounds instead of the simulated background.
2. **real_scene_simobj, seeds 2 and 3** (step 7's set).
3. **real_scene_patch_all, seeds 2 and 3** (step 7's set).

As for coherent's seeds, the seed changes the training run, not the synthetic set. Each job builds its set if it is missing. Real val at every 10% checkpoint with per-class AP printed, final checkpoint scored, never test.

## How real_bg_simobj is made
- **Objects and labels:** step 7's real_scene_simobj, unchanged (same scenes, seeds, objects, boxes).
- **Background:** 12 consecutive real TRAIN frames of one recording with no labelled object in any of them. There are 3,214 such windows (3,742 different frames) in all 18 recordings, and each sequence draws one at random. 2,505 windows (78%) come from the 8 recordings of 2019.
- **Adding the objects:** the simulator's noise-free object field is added to the background as a field, with random background phases (real phases are not published). It keeps the simulator's signal-to-noise ratio over the real noise floor at that range.
- **Same object contrast as step 7.** Every simulated set is rescaled to the real input's mean and spread, which stretches simulated dB by about 1.44. The same scaling is applied to the objects here, so the background is the only thing that changes.
- **Not fitted:** no object property is compared with real objects.

**Checks on the first 150 sequences** (`results/rd_step8/check.json`, `check.png`):
- Labels are identical to real_scene_simobj's.
- Frames without objects equal the real frames.
- Median object peak above its local floor, in real dB (this set / step 7 / real train): pedestrian 24.3 / 29.6 / 23.5, cyclist 27.0 / 25.5 / 22.8, car 28.4 / 28.1 / 30.2.

## Expected results
"Matters" = |Δ| > 0.042, as before. **Late drop** = best checkpoint's primary minus the final one > 0.042.

1. **real_bg_simobj (Ari): higher than real_scene_simobj (0.2455), and no late drop.**
   - Scored as primary > 0.2455, and best − final ≤ 0.042. It counts as a difference that matters above 0.2875.
2. **real_scene_simobj, seeds 2 and 3 (Claude):** each primary within 0.042 of seed 1 (0.2035–0.2875), no late drop in either.
3. **real_scene_patch_all, seeds 2 and 3 (Claude):** each primary within 0.042 of seed 1 (0.2264–0.3104), and the late drop repeats in both (seed 1: 0.369 → 0.268).

## Caveats
1. **The "no late drop" part is a weak test of the background.** real_scene_simobj (simulated background) has no late drop either. A direct test would be real patches on real backgrounds, which is not among these runs.
2. **One seed for run 1.** Compare it with real_scene_simobj's 3-seed mean once that exists.
3. **Real "empty" frames may hold unlabelled objects.** 6 of the 3,742 frames (0.2%) have a return more than 20 dB above the floor, away from zero Doppler and beyond range bin 8.
4. **The backgrounds come from the same 18 recordings as the scenes.** A sequence's background and its scene usually come from different recordings.
