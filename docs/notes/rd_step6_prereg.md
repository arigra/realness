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

## Result (job 25539, A6000, commit 4cf4edd; `results/rd_step6/val/real_scene_patch_unet_lr0.001_e200_s1.json`)
Per-class AP = centre AP averaged over radii 1/2/4, on real val, final checkpoint.

| run | primary | pedestrian | cyclist | car |
|---|---|---|---|---|
| coherent, seed 1 | 0.1785 | 0.408 | 0.077 | 0.050 |
| coherent, mean of 3 seeds | 0.1650 | 0.368 | 0.068 | 0.059 |
| **real_scene_patch, seed 1** | **0.1649** | **0.157** | **0.163** | **0.175** |

- **Prediction (car AP > 0.122): confirmed.** Car AP is 0.175, 3.5× coherent seed 1's.
- **Cyclist AP doubles** (0.163).
- **Pedestrian AP falls from 0.408 to 0.157,** so the primary score does not move (0.165).
- **Ari's reading:** a shortcut. The detector learns "real-looking = car or cyclist, simulated-looking = pedestrian", and real val pedestrians look real.

**Per checkpoint** (from `curve.jsonl`; the final checkpoint is the result, the curve is never used to choose one):

| checkpoint | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | .275 | .204 | .124 | .172 | .177 | .153 | .170 | .164 | .165 | .165 |
| pedestrian | .289 | .250 | .130 | .172 | .168 | .152 | .165 | .158 | .158 | .157 |
| cyclist | .287 | .202 | .118 | .164 | .161 | .160 | .168 | .162 | .163 | .163 |
| car | .249 | .158 | .125 | .179 | .201 | .146 | .177 | .172 | .175 | .175 |

The 10% checkpoint is the best one seen in any synthetic run so far (primary 0.275), and pedestrian AP falls over training. That fits a shortcut learned with training.

## Check: what the model calls the real val objects (`scripts/rd_step6_diagnose.py` → `results/rd_step6/diag/found.json`)
Definition as in step 5: a real object counts as found if a detection of any class with score ≥ 0.1 has its centre within 4 cells; "called" = the class of the nearest such detection.

| model | real pedestrians found | called ped / cyc / car | real cyclists found | called ped / cyc / car | real cars found | called ped / cyc / car |
|---|---|---|---|---|---|---|
| real-trained (gate, seed 1) | 82% | 562 / 121 / 2 | 73% | 34 / 224 / 11 | 63% | 0 / 0 / 374 |
| coherent (seed 1) | 38% | 257 / 48 / 9 | 21% | 14 / 45 / 17 | 17% | 0 / 48 / 53 |
| real_scene_patch | 36% | **85 / 214 / 1** | 28% | 5 / 95 / 2 | **9%** | 1 / 1 / 52 |

- **Pedestrians are still found as often as by coherent (36% vs 38%), but 71% of the found ones are called "cyclist"** (coherent: 15%). The pedestrian drop is a naming error, not lost detections, as the shortcut reading predicts. The confusion goes to cyclist, not car.
- **Car AP rose without finding more cars.** It finds about as many real cars and names them right (52 vs coherent's 53), even fewer at all (9% vs 17%), and no longer calls them cyclist (1 vs 48). With the same number of correct car hits, the higher AP must come from fewer false car detections or better-ranked true ones: precision, not recall (not measured directly).
- **The simulated pedestrian boxes are a different shape from real ones:** median 6 range × 12 Doppler cells, vs 5 × 5 in real train (the limb micro-Doppler is inside coherent's box). Pasted cyclist and car boxes are real-sized (7 × 7, 16 × 9). This is a second difference between the pasted and the simulated classes besides the look.
