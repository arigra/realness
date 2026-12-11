# RD study step 7: real scenes with simulated objects, or with all-real patches (pre-registration)

Written 2026-12-11 on Ari's instructions, **before any build or run**. Code: `src/rd_step7.py`, `scripts/rd_step7_train.py`. Jobs: `~/jobs/rd_step7_real_scene_simobj.sh`, `~/jobs/rd_step7_real_scene_patch_all.sh`.

## Why
Step 6 (`rd_step6_prereg.md`) gave real_scene_patch car AP 0.175 and cyclist AP 0.163, but pedestrian AP fell from 0.408 to 0.157 (coherent, seed 1).

- **Ari's reading:** a shortcut. Pasted real cars and cyclists sit next to simulated pedestrians, so the detector learns "real-looking = car/cyclist".
- **Step 6's check agrees:** real val pedestrians are found as often as before, but 71% of the found ones are called "cyclist".

The two runs separate the scene from the look:
- **real_scene_simobj** has real scenes and nothing real-looking. Is step 6's car gain from the scenes alone?
- **real_scene_patch_all** has real scenes and every class real-looking. Does the shortcut go away?

## The runs (coherent simulator, 1 seed, same protocol as every truth run)
- **Shared with step 6:** scenes, object placement, seeds and generators are step 6's, unchanged (`rd_step6.scene_table`, the "scenes" swap's `_from_label`).
- **Same scenes and objects in all three sets.** A smoke build (6 train + 2 val sequences) confirmed it: the classes in every frame are the same as in step 6's set, and in real_scene_patch_all every object centre is too.
- **real_scene_simobj:** coherent's own object models for all three classes; nothing is pasted. Boxes follow the simulator's box rule.
- **real_scene_patch_all:** every pedestrian, cyclist and car is removed from the render and replaced by a real train track of its class, as step 6 does for cars and cyclists (step 5's windows, matching, paste and real boxes).
  - The real pedestrian pool is 10 instances with 294 usable 12-frame windows; cyclists and cars are as in step 6 (11 and 28 instances).
- **Job:** it builds its own set with the committed code, trains and evaluates like the truth runs (real val at every 10% checkpoint, final checkpoint scored, never test). **Per-class AP is printed at every checkpoint** (`rd_truth_train.py` now prints it; the printout is the only change), and the final primary and per-class AP at the end.

## Expected results (written by Claude at Ari's request, before any build or run)
Per-class AP = centre AP averaged over radii 1/2/4 on real val, final checkpoint. "Matters" = |Δ| > 0.042, as before. The references are coherent seed 1 (0.408 / 0.077 / 0.050) and step 6 (0.157 / 0.163 / 0.175).

1. **real_scene_simobj: the scenes alone do not raise car AP well above 0.08, and pedestrians do not drop.**
   - car AP ≤ 0.122. The swap_scenes run (real-ish scenes, simulated cars) had 0.084.
   - pedestrian AP ≥ 0.366, i.e. no drop that matters from coherent's 0.408.
2. **real_scene_patch_all: the shortcut goes away. Pedestrians recover, and cars and cyclists keep their gain.**
   - pedestrian AP > 0.199 (step 6 + 0.042)
   - car AP > 0.122
   - cyclist AP > 0.119 (coherent + 0.042)
   - primary > 0.207 (coherent's 3-seed mean 0.165 + 0.042)

**How to read the outcomes:**
- **(1) and (2) both hold:** car AP needs real scenes *and* a real look (step 5's real look with simulated scenes gave 0.067), and step 6's pedestrian drop was the shortcut.
- **(1) car AP > 0.122:** step 6's car gain came from the scenes, not the patches.
- **(2) pedestrian stays ≤ 0.199:** the drop is not only the look shortcut. Candidates are the small real pedestrian pool or something else that differs between the classes.

**Also reported:**
- per-class AP at every checkpoint
- the step-6 check (`scripts/rd_step6_diagnose.py`: real val objects found at all, and what they are called) for both runs

## Caveats
1. **One seed each.** Car AP is seed-sensitive (0.040–0.105 within a 2-seed piece in step 4d).
2. **The real patch pools are small:** 10 pedestrian, 11 cyclist and 28 car instances. real_scene_patch_all's objects are copies of a few real people, bikes and cars.
3. **Box shapes differ.** In real_scene_simobj all boxes follow the simulator's box rule (pedestrian median 6 × 12 cells vs real 5 × 5). In real_scene_patch_all all boxes are real annotation boxes.
4. **Close objects stay rare** (step 6, caveat 1).
