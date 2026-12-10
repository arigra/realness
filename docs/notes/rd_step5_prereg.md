# RD study step 5: are the car and cyclist models what makes the new simulator bad? (pre-registration)

Written 2026-12-09 on Ari's instructions, **before any step-5 build or run**. Code: `src/rd_step5.py`, `scripts/rd_step5_calibrate.py`, `scripts/rd_step5_train.py`, jobs `~/jobs/rd_step5_<set>.sh`.

## What was looked at first (CPU and real TRAIN only; `scripts/rd_patches.py`, `results/rd_patches/`)
The average RD patch around each labelled object's **signal peak** (31 range × 21 Doppler cells; shape = (x − floor) / (peak − floor)), real train vs coherent vs tuned:

| class | half-height range × Doppler, real / coherent / tuned | what real has that coherent lacks |
|---|---|---|
| car | 6 × 3 / 3 × 3 / 4 × 3 | a long range tail behind the peak (≈0.3 at +5 cells); a broad Doppler skirt (≈0.33 at ±3, 0.23 at ±5, 0.14 at ±10) |
| cyclist | 5 × 3 / 3 × 3 / 3 × 3 | the same Doppler skirt (≈0.31 at ±3, 0.26 at ±5); slightly longer in range |
| pedestrian | 4 × 3 / 3 × 3 / 3 × 1 | a smaller skirt |

- **The ~15-cell car length and ~7-cell cyclist Doppler width in Ari's request are label-box sizes.** Measured from the signal they do not hold, so Ari chose (2026-12-09) the real mean profiles as the target for the fixed models.
- **The skirt is not the Doppler window alone.** `swap_windows` (no Doppler window) gives a 1-cell half-height width and only ≈0.1 at ±3.
- tuned reproduces the skirt.

## Runs (coherent simulator, same scenes and seeds as `coherent`; 1 seed each; chained, one GPU at a time)
1. **`real_car_patch`:** every simulated car is removed from the render and replaced by a real car track from real TRAIN maps.
2. **`real_cyc_patch`:** the same for cyclists.
3. **`car_fixed`:** coherent's car plus:
   - spinning wheels: 4 rolling rims × 12 points, with exact micro-Doppler from 0 to 2v
   - persistent body scatterers along the length
4. **`cyc_fixed`:** coherent's cyclist with a larger rolling-rim share, plus 2 pedalling feet.

The exact definitions are in the `src/rd_step5.py` docstring. Key choices (Ari: "real track", 2026-12-09):

**Real patches**
- **Track:** one real instance over 12 consecutive real train frames (`annotations_instance_oriented.json`), with windows starting every 4 frames.
- **Excluded windows:** one whose patch leaves the range axis, or contains another labelled box.
- **Pool:**

  | class | instances | windows tried | usable | rejected at range edge | rejected for another box |
  |---|---|---|---|---|---|
  | car | 28 | 563 | 449 | 91 | 23 |
  | cyclist | 11 | 274 | 213 | 21 | 40 |

- **Matching:** among the 20 windows nearest in mean range to the simulated object, the nearest in mean Doppler.
- **Paste:** frame i of the window goes to frame i of the sequence, peak on the simulated label cell. The patch's local floor is matched to the simulator's. The edges are tapered over 4 cells.
- **Zero-Doppler columns away from the peak are not pasted.** This applies in both the source and the target, so the real static stripe does not land at a wrong velocity and the simulator's own static stripe is kept. This was added after a visual check on 12 sequences showed the moved stripe.
- **Label:** the real box, translated with the peak, and only in frames where the simulator labels the object.

**Fixed models**
- New scatterers draw from a second generator (`SWAP_SEED` + seed), so everything else is coherent's.
- The object's total RCS keeps coherent's definition.
- "Velocity spread from the viewing angle" needs no new code: coherent already projects every scatterer's exact 3-D velocity on its own line of sight.
- **Shares (calibration):** chosen by `scripts/rd_step5_calibrate.py`. Grid point closest (L1) to the real train mean range and Doppler profiles, on the first 150 training seeds (no val, test or detector score). → `results/rd_step5/calibration.json`.
- **This is the one place step 5 fits anything to real data.** It follows Ari's instruction to match real; it departs from the rule that simulators come from specs.

**Calibration result** (`results/rd_step5/calibration.json`, from the logs). Ari's 2026-12-09 23:05 instruction: finish only if under 10 more minutes, else stop and use the best point so far. About 14 minutes remained, so it was stopped at 10 of 16 car points and 5 of 8 cyclist points.

| model | chosen | L1 to real | coherent's L1 | why |
|---|---|---|---|---|
| car_fixed | rim 0.25, body 1.0 | 0.101 | 0.143 | best of the 10 done |
| cyc_fixed | rim 0.30, feet ≈ 0 | 0.097 | 0.097 | best of the 5 done |

- **The cyclist pick changes nothing.** Every change tried moved the cyclist profile away from real (rim 0.45 / 0.6, feet 0.1: L1 0.107–0.121), so the best point is coherent's own cyclist. **cyc_fixed is therefore coherent plus 2 negligible scatterers per cyclist:** effectively a seed-1 retrain of coherent, whose seed 1 scored 0.1785 with cyclist .077. It stays in the chain as Ari ordered; dropping it costs nothing.
- **The car fit is still at the grid edge.** body 1.0 is the largest value tried, and the remaining points were not run. The half-height width stays 3 × 3 cells at every point (real: 6 × 3). The gain is in the tail and skirt, not the half-height width.
- **Outlier:** rim 0.5 with no body gives L1 0.70, because the peak sits on lone rim points.

## Rule (as steps 2–4)
- **Score:** real-val primary of the final checkpoint.
- **Matters:** |score − 0.1650| > 0.042 (coherent mean, 3 seeds: 0.1650 [0.141–0.179]).
- **Also reported:** per-class primary, against coherent's per-class range: ped .368 [.297–.408], cyc .068 [.058–.077], car .059 [.050–.070]. Car AP is seed-sensitive (.040–.105 across 2-seed pieces, step 4d), so a single-seed car change under about 0.05 is not interpreted.
- **Test:** never evaluated.

## Predictions (Ari, 2026-12-09, before any build or run)
1. **real_car_patch:** car AP rises well above coherent's 0.059.
2. **real_cyc_patch:** cyclist AP rises well above coherent's 0.068.
3. **car_fixed:** car AP rises above 0.059.
4. **cyc_fixed:** cyclist AP rises above 0.068.

**Scoring** (my operationalisation, fixed now):
- **"well above":** class AP > coherent mean + 0.042 (the study's "matters" margin), i.e. car > 0.101, cyclist > 0.110.
- **"above":** class AP > coherent mean (0.059 / 0.068).
- **Within coherent's own 3-seed range** (car .050–.070, cyclist .058–.077): flagged as within seed noise, whichever side of the mean it lands.
- **Class AP:** the per-class primary, centre AP averaged over radii 1/2/4.

## How the jobs run (Ari, 2026-12-09)
- **No set is built in the session.** Each batch job builds its own set at the start if it does not exist, with the committed code (`src/rd_step5.py`, md5-keyed as before).
- **Then** it trains and evaluates exactly like the truth runs (`scripts/rd_step5_train.py` = `rd_truth_train.main`).
- **At the end** it prints the final real-val primary and the per-class AP.
- **Chain:** real_car_patch → real_cyc_patch → car_fixed → cyc_fixed, afterany, on shared_a6000.

## Caveats
1. **Small real pool.** 28 car and 11 cyclist instances; a pasted class can be memorised. Real val has other instances.
2. **The pasted class gets real-annotation boxes** (translated), while the other classes keep the simulator's box rule. So a patch run changes the label convention for that class as well as its appearance. Centre AP is scored on box centres, and the real box keeps its real offset from the peak.
3. **The real floor is the median of the 31 × 21 patch,** object included, while the simulator's is taken without the object. The bias is small: the object is a few % of the cells.
4. **The fixed models are calibrated on mean profiles,** not per-object distributions.
5. **One seed each.**

## Step 5 results (real val, seed 1, A6000, commit 5d3b61d; recorded 2026-12-10)
| run | primary | Δ vs coherent mean | ped | cyc | car | matters |
|---|---|---|---|---|---|---|
| coherent mean [3 seeds] | 0.1650 | | .368 [.297–.408] | .068 [.058–.077] | .059 [.050–.070] | |
| real_car_patch | 0.1075 | **−0.058** | .221 | .034 | .067 | **yes (worse)** |
| real_cyc_patch | 0.1424 | −0.023 | .275 | **.106** | .046 | no |
| car_fixed | 0.1523 | −0.013 | .302 | .072 | **.082** | no |
| cyc_fixed | 0.1448 | −0.020 | .328 | .065 | .042 | no |

### Ari's predictions, scored
1. **real_car_patch, car AP well above 0.059 (> 0.101): not confirmed.** Car is .067, inside coherent's own range. The primary *drops*: pedestrian and cyclist AP fall.
2. **real_cyc_patch, cyclist AP well above 0.068 (> 0.110): not confirmed, but close.** Cyclist is .106, above coherent's range (.058–.077) but short of the margin.
3. **car_fixed, car AP above 0.059: confirmed.** Car is .082, above coherent's range. One seed, and car AP is seed-sensitive (.040–.105 in step 4d).
4. **cyc_fixed, cyclist AP above 0.068: not confirmed.** Cyclist is .065, as expected for a model equal to coherent's.

## Checks before trusting step 5 (Ari, 2026-12-10; `scripts/rd_step5_diagnose.py`, `results/rd_step5/diag/`)
1. **Pasting looks right** (`examples_car.png`, `examples_cyclist.png`). The pasted objects look like the real ones, sit on their label, and the static stripe is the simulator's. Two visible differences:
   - the pasted window's real texture (horizontal streaks) shows faintly against the simulated background
   - real annotation boxes are often much larger than the visible signal; that is the real labels' convention
2. **Real val cars found at all.** Found = a detection of any class with score ≥ 0.1 within 4 cells of the box centre.

   | model | cars found (of 595) | called car / cyclist / ped | cyclists found (of 371) | called cyc / car / ped |
   |---|---|---|---|---|
   | real-trained (gate s1) | 63% | 374 / 0 / 0 | 73% | 224 / 11 / 34 |
   | coherent s1 | **17%** | 53 / 48 / 0 | 20% | 45 / 17 / 14 |
   | real_car_patch | **13%** | 74 / 5 / 0 | 19% | 13 / **54** / 2 |
   | real_cyc_patch | 5% | 17 / 10 / 0 | 22% | 65 / 2 / 13 |
   | car_fixed | 18% | 76 / 31 / 0 | 16% | 29 / 3 / 28 |

   At score ≥ 0.3 every rate is lower, with the same pattern (`found.json`).
   - **The problem is finding cars, not naming them.** Every synthetic model finds under 20% of real cars, against 63% for the real-trained one.
   - **Real car patches fix the naming and not the finding.** Coherent calls half of the cars it finds "cyclist"; real_car_patch calls them car. It finds no more of them, and it now calls real cyclists "car".
3. **Where the labels sit** (`where.png`, real train vs coherent train):
   - **Cars:** coherent's are further away (median 25.9 m vs 18.9 m; real has many cars at 2–6 m, coherent almost none). They recede more often: 31% approaching vs 52% real.
   - **Car speeds:** real cars cluster at +2.5–3.5 m/s approaching, where coherent has almost none.
   - **Cyclists:** coherent's are further (median 20.3 vs 14.6 m) and much faster (median |v| 3.8 vs 1.7 m/s). Real cyclists stay within about ±3 m/s; coherent's spread to ±8 m/s, with almost none between +0.5 and +3 m/s.
   - So even a perfect real patch is placed where and how fast real objects rarely are. The scene distribution (positions and speeds) is a candidate the patches did not test.
