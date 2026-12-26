# Shortcut confusion counts and memorisation search (2026-12-26)

Script: scripts/rd_shortcut_memo.py (inference only; real VAL for the detectors, never test; generated TRAINING
samples vs the real TRAINING split). Outputs: results/rd_shortcut/confusion.json, memorisation_nn.json.

## 1. Where the 15% and 71% come from

Definition (scripts/rd_step6_diagnose.py, unchanged): a real val object is **found** if a detection of any class with
score ≥ 0.1 has its centre within **4 cells** of the box centre (Doppler circular); it is **called** the class of the
nearest such detection. Rate = called "cyclist" / found pedestrians. Real val has 835 pedestrians.

| model (seed) | found pedestrians | called ped / cyc / car | ped → cyclist |
|---|---|---|---|
| coherent (s1) | 314 | 257 / **48** / 9 | **15.3%** (48/314) |
| real_scene_patch (s1) | 300 | 85 / **214** / 1 | **71.3%** (214/300) |

Both published numbers are seed 1 and they are a **matched-seed** pair (same seed, same definition). With all seeds:

| model | ped → cyclist per seed (thr 0.1, r 4) | mean | found pedestrians per seed |
|---|---|---|---|
| real (gate recipe) | 17.7 / 14.8 / 15.8% | 16.1% | 685 / 657 / 633 |
| coherent | 15.3 / 5.7 / 9.1% | **10.0%** | 314 / 176 / 361 |
| real_scene_patch | 71.3% (1 seed; seeds 2–3 queued, batch 2 B) | 71.3% | 300 |
| real_scene_simobj | 13.9 / 8.7 / 15.4% | 12.7% | 474 / 541 / 475 |
| real_scene_patch_all | 5.1 / 7.0 / 4.8% | 5.6% | 469 / 587 / 519 |
| real_bg_patch_all | 8.2 / 10.6 / 15.3% | 11.3% | 564 / 500 / 530 |
| real_patch_shuffled | 4.3 / 1.9 / 8.8% | 5.0% | 507 / 411 / 468 |

Threshold sensitivity (real_scene_patch s1 / coherent 3-seed mean): score ≥ 0.05, radius 2: 74.3% / 9.8%;
score ≥ 0.1, radius 4: 71.3% / 10.0%; score ≥ 0.3, radius 4: 70.5% / 10.2%. The confusion does not depend on the
matching thresholds. Coherent's seed-1 value (15.3%) is its highest seed; against coherent's 3-seed mean (10.0%) the
gap is larger, not smaller. Even the real-trained detector calls 16% of found pedestrians "cyclist", so the baseline
confusion is not zero; real_scene_patch is 4–7× above every other source. Pasting real patches for ALL classes
(real_scene_patch_all, 5.6%) removes the confusion, consistent with the shortcut "real-looking = car/cyclist".
real_scene_patch has one seed; its seeds 2–3 are queued (journal_batch2_prereg.md, B) and the claim is stated as
seed-1 until they finish.

## 2. Memorisation: nearest neighbour over the whole real train set

The earlier check (results/rd_gen/memorisation.json) compared each generated sample with ONE real frame (its source).
Here every generated sample (300 per set, with objects, seed 0) is compared with **all 8,088 real train frames**
(18 recordings): Pearson correlation of frame t, whole map and object region (its boxes padded by 2 cells).
Null: the same search for 300 real train frames with objects, excluding their own recording (a best match over
thousands of frames is high by selection alone).

| set | region | best match (median) | best outside source recording | real null (best other recording) | corr. with own source | real next-frame corr. | best = source / within ±3 frames | source rank (median) |
|---|---|---|---|---|---|---|---|---|
| gen_real_scenes | whole | 0.803 | 0.799 | 0.781 | 0.743 | 0.787 | 5% / 17% | 1112 |
| | object | 0.773 | 0.752 | 0.732 | 0.578 | 0.697 | 9% / 22% | 32 |
| gen_n25 | whole | 0.517 | 0.517 | 0.781 | 0.402 | 0.768 | 0% / 0% | 3574 |
| | object | 0.694 | 0.693 | 0.732 | 0.317 | 0.667 | 3% / 8% | 2456 |
| gen_n50 | whole | 0.708 | 0.707 | 0.781 | 0.660 | 0.779 | 2% / 8% | 2654 |
| | object | 0.693 | 0.688 | 0.732 | 0.420 | 0.665 | 5% / 12% | 384 |
| gen_n100 | whole | 0.785 | 0.778 | 0.781 | 0.750 | 0.780 | 9% / 22% | 525 |
| | object | 0.730 | 0.697 | 0.732 | 0.593 | 0.664 | 16% / 36% | 8 |
| gen_n250 | whole | 0.801 | 0.794 | 0.781 | 0.783 | 0.783 | 19% / 41% | 25 |
| | object | 0.793 | 0.747 | 0.732 | 0.728 | 0.703 | 24% / 53% | 3 |

Reading:
- **No copying by the pre-registered rule** (rd_gen_memorisation.py: median own-source correlation above the median
  real next-frame correlation by > 0.10, object region) for any set: the largest margin is gen_n250, +0.025.
- Whole-map best matches sit at the real null (0.78–0.80 vs 0.78): generated maps are as close to some real frame as
  real frames are to frames of other recordings, not closer.
- With more training windows the generator's samples move toward their source recording (gen_n250: the best match
  is within ±3 frames of the source in 53% of object regions; median source rank 3 of 8,088). The DiT is conditioned
  on the source's object positions, so frames of the same recording with objects at the same cells are the expected
  nearest neighbours; this is closeness to the conditioning scene, not a pixel copy (own-source correlation 0.73 vs
  the real data's own next frame 0.70).
- gen_n25 does not reproduce its 25 training windows (own-source 0.32 object, 0.40 whole) and its whole maps are far
  from every real frame (best 0.52 vs null 0.78): at N = 25 the generator under-fits rather than memorises.
