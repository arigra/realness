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

## Results (jobs 25624 and 25816, A6000; `results/rd_step7/val/`)
Per-class AP = centre AP averaged over radii 1/2/4, on real val, final checkpoint, seed 1. (A first real_scene_patch_all job, 25625, stopped before training on a W&B timeout; 25816 is the run.)

| run | primary | pedestrian | cyclist | car |
|---|---|---|---|---|
| coherent, mean of 3 seeds | 0.1650 | 0.368 | 0.068 | 0.059 |
| coherent, seed 1 | 0.1785 | 0.408 | 0.077 | 0.050 |
| real_scene_patch (step 6) | 0.1649 | 0.157 | 0.163 | 0.175 |
| **real_scene_simobj** | **0.2455** | **0.447** | **0.193** | **0.097** |
| **real_scene_patch_all** | **0.2684** | **0.446** | **0.191** | **0.168** |

**Scored against the expected results: all parts hold.**
1. **real_scene_simobj:** car 0.097 ≤ 0.122, pedestrian 0.447 ≥ 0.366.
2. **real_scene_patch_all:** pedestrian 0.446 > 0.199, car 0.168 > 0.122, cyclist 0.191 > 0.119, primary 0.2684 > 0.207.

**What this says** (one seed each):
- **Real scenes alone raise the primary by 0.080 over coherent's mean,** mostly through cyclists.
- **The pedestrian drop of step 6 is gone** once all classes have the same kind of look, as the shortcut reading predicts.
- **Real looks add mainly to cars** (0.168 vs 0.097). The two primaries differ by 0.023, less than the 0.042 that matters.

**Per checkpoint** (the final checkpoint is the result; the curve is never used to choose one):

| checkpoint | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| simobj primary | .239 | .216 | .239 | .220 | .218 | .234 | .241 | .243 | .245 | .245 |
| simobj pedestrian | .451 | .381 | .415 | .412 | .407 | .430 | .444 | .440 | .445 | .447 |
| simobj cyclist | .163 | .202 | .228 | .170 | .170 | .184 | .187 | .193 | .194 | .193 |
| simobj car | .103 | .065 | .076 | .079 | .078 | .089 | .093 | .096 | .098 | .097 |
| patch_all primary | **.369** | .281 | .256 | .271 | .162 | .236 | .268 | .274 | .268 | .268 |
| patch_all pedestrian | .505 | .477 | .409 | .470 | .280 | .384 | .441 | .455 | .447 | .446 |
| patch_all cyclist | **.325** | .173 | .222 | .159 | .097 | .185 | .198 | .201 | .191 | .191 |
| patch_all car | **.277** | .194 | .137 | .184 | .109 | .140 | .165 | .167 | .167 | .168 |

- **Ari's note: real_scene_patch_all peaked at 10% (primary 0.369, car 0.277, cyclist 0.325) and then fell; the only simulated part left in it is the background.**
- **Evidence that the background alone does not explain the fall:** real_scene_simobj has the same simulated background and does not fall (0.239 at 10%, 0.2455 at the end). The sets that fall are the two with pasted real patches (step 6: 0.275 → 0.165). They also share a small pool of copies (10 / 11 / 28 real instances), paste seams, and real objects on simulated noise.

**Found / called check** (`scripts/rd_step7_diagnose.py` → `results/rd_step7/diag/found.json`; score ≥ 0.1, within 4 cells):

| model | real pedestrians found | called ped / cyc / car | real cyclists found | called ped / cyc / car | real cars found | called ped / cyc / car |
|---|---|---|---|---|---|---|
| real_scene_simobj | 57% | 404 / 66 / 4 | 49% | 18 / 157 / 5 | 20% | 0 / 27 / 93 |
| real_scene_patch_all | 56% | 444 / 24 / 1 | 30% | 37 / 73 / 2 | 12% | 4 / 0 / 68 |
| real_scene_patch_all, 10% checkpoint | 97% | 679 / 130 / 1 | 96% | 138 / 200 / 19 | 84% | 27 / 74 / 400 |

Between 10% and the end, real_scene_patch_all stops finding most real cars and cyclists at this score. The counts at 10% are not directly comparable: an early model gives more low-score detections.
