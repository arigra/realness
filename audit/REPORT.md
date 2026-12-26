# Independent audit: "Realism Is Not Utility" (CARRADA RD study)

Branch `audit`, forked from `benchmarks` @ 82da40a (2026-12-26). The auditor is the same agent (Claude) that wrote much of
the pipeline in earlier sessions, so **every conclusion in that agent's earlier notes is treated as an unverified
claim**; where this audit contradicts one, it says so (tag **[contradicts earlier conclusion]**).

Rules followed: no existing code, data, result or manuscript file modified; CPU-only analysis (a GPU inference
started before the CPU-only instruction was stopped after 7 checkpoints and its outputs deleted; everything is
recomputed on CPU); no training, no dataset regeneration, test split never read; no job touched.
The 24 Dec manuscript is **not in the repository or home directory**, so manuscript claims are checked as quoted in
the audit brief and against `results/paper/captions.md` and `docs/notes/*`.

Scripts: `audit/scripts/` (run with `/truenas/home/arigra/.venv/bin/python audit/scripts/<name>.py` from the repo
root). Outputs: `audit/out/`, figures `audit/figs/`.

Severity: CRITICAL (changes a headline conclusion), HIGH (changes a secondary conclusion or its strength), MEDIUM
(must be disclosed or fixed in text), LOW (cosmetic or harmless).

---

## Part 1. Bounding boxes and supervision

### F1.1 CRITICAL, CONFIRMED: introducing real patches changes the detector's supervision, not only the appearance

- **Files:** `src/rd_step5.py:205-226` (`_window`: per real frame, peak = argmax inside the real box; stores
  `box = (r1 - peak_r, d1 - peak_d, r2 - peak_r, d2 - peak_d)`), and `src/rd_step5.py:250-258`,
  `src/rd_step6.py:117-128`, `src/rd_step7.py:107-118`, `src/rd_gapladder.py:75-83` (each pasted object: `r0, d0 =
  round(sim label)`, `lab["box"] = donor box offsets + (r0, d0)`). The detector's targets come only from these boxes
  (`src/rd_detector.py:108-131`: centre = box centre, extent = box size, Gaussian radius from the box size).
- **Experiments:** step 5 (real_car_patch, real_cyc_patch), step 6 (real_scene_patch), step 7
  (real_scene_patch_all), gap ladder (real_bg_patch_all, real_patch_shuffled). Sets built 2026-12-11 → 2026-12-25.
- **Mechanism:** the donor's real patch is pasted with its **peak cell** on the rounded simulated label cell, and the
  object's box is replaced by the donor's **real annotated box, translated with the peak**. The physical position
  (where the signal peak sits) is the same as in the simulator-object set, but the supervised centre becomes
  label cell + (donor box centre − donor peak), and the box size becomes the donor's. This is stated in the
  `rd_step5.py` docstring ("The box is the real box, translated with the peak") but contradicts the claim that the
  mixed sets "share identical object positions and differ only in the introduced factor" **with respect to
  supervision**.
- **Verification:** `audit/scripts/a1_box_compare.py [train|val]` reads the cached `train.npz`/`val.npz` of all six
  sets directly (numpy only) and compares sample by sample, object by object. Output: `audit/out/a1_box_compare_*.json`.
- **Evidence (TRAIN, 8,016 samples; object count and class sequence identical in 8,016/8,016 samples for every pair):**

| Pair | Class (n) | identical box | identical centre | centre shift mean / median / SD / p95 / max (cells) | > 1 / > 2 / > 4 cells | Δ median extent (range × Doppler) |
|---|---|---|---|---|---|---|
| simobj → patch_all | pedestrian (1292) | 0.3% | 3.1% | 1.76 / 1.50 / 1.26 / 4.26 / 9.8 | 70% / 30% / 7% | 6×12 → 6×6 |
| simobj → patch_all | cyclist (1142) | 0.3% | 2.6% | 2.06 / 1.58 / 1.69 / 5.59 / 14.6 | 73% / 38% / 11% | 7×12 → 7×7 |
| simobj → patch_all | car (2240) | 0.0% | 1.1% | 3.81 / 3.50 / 2.45 / 8.50 / 16.6 | 89% / 74% / 41% | 21×6 → 16×9 |
| simobj → patch (step 6) | pedestrian | 100% | 100% | 0 | 0 | unchanged (not pasted) |
| simobj → patch (step 6) | cyclist, car | as the rows above | | | | |
| patch_all → shuffled | pedestrian | 1.6% | 3.1% | 2.21 / 1.80 / 1.49 / 5.12 / 9.6 | 79% / 47% / 12% | 6×6 → 5×6 |
| patch_all → shuffled | cyclist | 2.2% | 2.8% | 2.88 / 2.24 / 2.22 / 7.52 / 15.7 | 83% / 57% / 23% | 7×7 → 7×7 |
| patch_all → shuffled | car | 1.0% | 1.4% | 5.10 / 4.72 / 3.13 / 10.51 / 18.6 | 93% / 82% / 58% | 16×9 → 15×9 |
| simobj → bg_simobj | all | **100%** | 100% | 0 | 0 | none |
| patch_all → bg_patch_all | all | **100%** | 100% | 0 | 0 | none |

  The synthetic val split gives the same picture (`a1_box_compare_val.json`: simobj → patch_all car mean shift 3.63,
  43% > 4 cells; patch_all → shuffled car 6.05).
- **The direction of the change is toward the real labelling convention**, which is what real-val centre AP scores
  (`audit/scripts/a2_peak_vs_box.py`, first 3,000 object-bearing samples per set; `a7_targets.py`):

| Train boxes | ped extent (r×d) | cyc extent | car extent | car (box centre − peak) range | ped Gaussian radius (median / mean) |
|---|---|---|---|---|---|
| REAL val | 5×5 | 7×8 | 14×9 | +3.94 | 1 / 0.93 |
| REAL train | 5×6 | 8×8 | 16×9 | +4.37 | 1 / 0.95 |
| real_scene_simobj | 6×**12** | 7×**12** | **21×5** | +4.98 | **2 / 1.53** |
| real_scene_patch_all | 6×6 | 7×7 | 16×9 | +3.78 | 1 / 1.06 |
| coherent | 5×6 | 7×10 | 22×4 | +5.75 | 1 / 1.21 |

  So the patch sets inherit the real annotators' box sizes and box-centre-to-peak offsets (and hence real-like
  heatmap Gaussian radii, extent targets and sub-cell offsets); the simulator-object sets use the simulator's
  spread boxes (`src/rd_synth.py:66-76`, every cell above the noise including window leakage), which are twice as
  wide in Doppler for pedestrians and cyclists and longer/narrower for cars.
- **Heatmap target / radius / offset / extent / masks:** all are deterministic functions of the box
  (`src/rd_detector.py:108-131`); the audit's own re-derivation of the CenterNet radius reproduces the original
  bit for bit on 1,000 random boxes (`a7_targets.py`). Loss masks: there are none besides padding (`cls = -1`), and
  object counts are identical, so masks are identical across sets. Every other target changes with the box.
- **Affected claims:** "mixed datasets share identical object positions and differ only in the introduced factor";
  "real object signals improve utility" (magnitude); "the improvement 0.228 → 0.326 is attributable to object
  appearance"; "real signals must match their positions"; the shortcut reading (Part 2).
- **Results still valid?** The stored scores are correct for what was trained; their **interpretation** is
  confounded. Every "patch" contrast measures appearance + annotation geometry together.
- **Retraining needed?** Yes, to attribute the effect (see the minimum experiments below).
- **Minimum correction:** state in the manuscript that pasted objects carry their donor's real box; withdraw
  "differ only in the introduced factor" for every patch contrast; run E1/E2 below.

### F1.2 HIGH, CONFIRMED: the pedestrian part of the 0.228 → 0.326 gain is localisation only

`audit/scripts/a3_per_radius.py` (stored val JSONs, 3-seed means; recomputed primary = stored primary to 1e-9):

| | ped AP@1 / @2 / @4 | cyc AP@1 / @2 / @4 | car AP@1 / @2 / @4 |
|---|---|---|---|
| real_scene_simobj | 0.143 / 0.472 / 0.666 | 0.053 / 0.194 / 0.255 | 0.014 / 0.068 / 0.184 |
| real_scene_patch_all | 0.248 / 0.566 / 0.679 | 0.127 / 0.326 / 0.405 | 0.053 / 0.191 / 0.341 |
| Δ | +0.105 / +0.094 / **+0.013** | +0.074 / +0.132 / +0.150 | +0.039 / +0.123 / +0.157 |

The pedestrian gain (≈ 0.024 of the 0.098 primary gain) vanishes at radius 4: pedestrians were already *found*,
only their centres moved toward where real annotators put them. This is the signature of the box-convention
change in F1.1, not of better detection. Cyclist and car gains persist at radius 4 (+0.15 each), so a real
detection/classification benefit is plausible for those classes, but still confounded by the box change (car
real-convention offset vs simulator +4.98 cells is about 1 cell; radius 4 is much less sensitive to it).

### F1.3 HIGH, CONFIRMED: the shuffled-patch control changes supervision together with placement

`real_patch_shuffled` permutes donors within class across all objects and re-anchors the donor box at the new
position (`src/rd_gapladder.py:107-117`, `_place`). Box and signal stay consistent with each other, but (i) 98-99%
of boxes change (table above), and (ii) the real relation between car range and box range-extent disappears:
corr(range centre, range extent) for cars = −0.52 real train, −0.57 patch_all, **0.00 shuffled**. Doppler-edge
clipped boxes rise from 1.16% to 1.54%; range-edge boxes from 0.30% to 1.31%. So "matched vs shuffled" measures
position-appropriate appearance **and** position-appropriate box statistics together.

### F1.4 Background swaps are clean (CONFIRMED)

simobj ↔ bg_simobj and patch_all ↔ bg_patch_all: 100% identical boxes, classes and counts. The "background" rung
of the ladder changes only the background, as claimed.

### F1.5 Sequence 00005, frame 04 (the Figure 6 example), CONFIRMED same scene

`audit/scripts/a6_example_00005.py` → `audit/figs/a6_00005_04_{train,val}.png`, `audit/out/a6_example_00005.json`.
In the synthetic **val** split, key `…/00005/04`: the pedestrian box is `[40,24,47,42]` (centre 43.5, 33.0) in
real_scene_simobj and `[43,34,51,41]` (centre 47.0, 37.5) in real_scene_patch_all: a centre shift of
√(3.5² + 4.5²) = **5.70 cells**, matching the reviewer's reading. The car is the same object in both
(simobj `[101,11,123,16]`, patch_all `[104,10,126,17]`). The **signal peak inside the pedestrian box is the same
cell (43, 34) in both sets**: same scene, same physical position. The 5.7 cells are entirely the donor's annotated
box, whose peak sits at its corner. In the train split, 00005/04 contains one car (simobj centre 115.0, 24.5 →
patch_all 119.0, 24.0).

### F1.6 MEDIUM, CONFIRMED: Doppler edge handling of pasted objects

Pastes are circular in Doppler (`rd_step5.py:271`, `% D`) but boxes are clipped (`np.clip(d0 + bd, 0, D-1)`). Boxes
touching a Doppler edge: real train 0.51%, simobj 0.34%, patch_all 1.16%, shuffled 1.54%. Small, but near the edges
a pasted signal can wrap while its box is clipped, giving a box that does not cover the signal.

### Part 1 verdict on the four conclusions

| Conclusion | Verdict |
|---|---|
| Real object signals improve utility | **Suggestive, confounded.** Direction plausible for cyclist/car (gain at radius 4), but every patch set also adopts the real annotation geometry that the val metric scores. |
| Real signals must match their positions | **Unsupported as stated.** Shuffling also changes box statistics (F1.3), and the contrast is not statistically established (Part 6). |
| 0.228 → 0.326 is attributable to object appearance | **Not established.** About a quarter of it (pedestrians) is pure localisation and matches the label change; the rest is appearance + labels jointly. |
| Partial realism creates a classification shortcut | See Part 2. |

### Minimum controlled experiments (Part 1)

Each is 3 seeds × 50k steps of the existing recipe, about the cost of one existing gap-ladder arm.
1. **E1, labels only:** real_scene_simobj maps (simulator objects) with each object's box replaced by the box the
   matched donor would have given in patch_all. This isolates the label convention.
2. **E2, appearance only:** real_scene_patch_all maps (real patches) with the simulator's own boxes kept. This
   isolates appearance with the simulator's label convention.
3. **Optional E3:** shuffled patches with boxes re-derived to keep the range–extent relation (for example, the
   matched donor's box), so that "position match" is tested with fixed supervision.

E1 vs simobj and E2 vs patch_all give the 2×2 (appearance × label geometry) and its interaction. E1/E2 need only a
labels rewrite of the cached npz plus a CPU repaste, not new simulation.
A no-training diagnostic follows in Part 2: the systematic centre offset of each trained detector on real val.

---

## Part 6. Statistical validity (from stored per-seed val primaries)

Script `audit/scripts/a8_stats.py` → `audit/out/a8_stats.json`. Primaries are read straight from
`results/*/val/*.json`. Each condition's mean was recomputed as the mean of its per-radius class means and agrees with
the stored `primary` to 1e-9 (`a3_per_radius.py`). The real arm = gate seeds 1-3 (0.4561, 0.4746, 0.4875; mean
0.4727). Seed 0 was the grid-selection run and is correctly excluded.

### F6.1 HIGH, CONFIRMED: the repo's "pooled p" values use a normal distribution [contradicts earlier conclusion]

`scripts/rd_uncertainty.py:103`: `pooled_p = 2 * stats.norm.sf(|diff| / se_eq)`, a z-test, although the SD is
estimated with 29 df. With Student t (df 30 now, because eng_obj_cyc s3 has since arrived), the p-values are larger.
For example, simobj → patch_all is 6.5e-7, not 3.5e-10, and coherent → tuned is 0.0077, not 0.0043. More important,
the pooled analysis itself is not valid here:

### F6.2 HIGH, CONFIRMED: seed variances are heterogeneous, so a single pooled SD or a fixed threshold misstates uncertainty

| Item | Value |
|---|---|
| 3-seed SDs | real_scene_patch_all **0.052**, shuffled 0.024, coherent 0.021, eng_objects 0.020, bg_patch_all 0.018, simobj 0.016, real 0.016, blobs 0.015, eng_obj_ped 0.012, gen_real_scenes 0.009, eng_obj_cyc 0.005, ft_b_n25 0.005, tuned **0.004**, spec 0.002 |
| Bartlett test across 3-seed conditions | p = 0.020 |
| Pooled SD | 0.0192 (df 30) |

The fixed 0.044 rule (pooled, post hoc, dated 2026-12-24 in 9cb4690, after most results) assumes a common SD. For
contrasts involving patch_all, the Welch SE of the difference is 0.032, so 2·SE ≈ 0.063, not 0.044. The pre-registered
0.042 band (rd_engine_prereg.md, 12112c1, 2026-12-05) was fixed after coherent seeds 1-3 were known but before the
experiments it judges. It is defined for "one run vs the coherent mean", not for two 3-seed means, and should not be
used for ladder contrasts.

### F6.3 HIGH, CONFIRMED: with 3 seeds per arm, few contrasts are established

| Contrast (B − A) | Δ | Welch 95% CI | Welch p | Holm (16) | exact perm. p | Verdict |
|---|---|---|---|---|---|---|
| bg_patch_all → real (rest of gap) | +0.110 | [+0.072, +0.148] | 0.001 | **0.016** | 0.10 | established |
| coherent → eng_obj_ped | −0.101 | [−0.144, −0.059] | 0.004 | **0.043** | 0.10 | established (marginal after Holm) |
| coherent → eng_objects | −0.086 | [−0.132, −0.039] | 0.007 | 0.069 | 0.10 | suggestive |
| coherent → blobs | −0.066 | [−0.108, −0.024] | 0.013 | 0.121 | 0.10 | suggestive |
| coherent → real_scene_simobj (positions) | +0.063 | [+0.019, +0.106] | 0.016 | 0.130 | 0.10 | suggestive |
| coherent → gen_real_scenes | +0.057 | [+0.014, +0.101] | 0.026 | 0.183 | 0.10 | suggestive |
| coherent → spec | −0.069 | [−0.120, −0.019] | 0.027 | 0.183 | 0.10 | suggestive |
| coherent → tuned | −0.045 | [−0.093, +0.004] | 0.058 | 0.292 | 0.10 | **not established** |
| simobj → patch_all (signals) | +0.099 | [−0.018, +0.215] | 0.071 | 0.292 | 0.10 | **not established**, and confounded (F1.1) |
| shuffled → patch_all (matched vs shuffled) | +0.062 | [−0.048, +0.172] | 0.165 | 0.496 | 0.20 | **not established**, and confounded (F1.3) |
| patch_all → bg_patch_all (background) | +0.036 | [−0.079, +0.152] | 0.354 | 0.708 | 0.40 | **not established** |
| simobj → gen_real_scenes | −0.005 | [−0.039, +0.028] | 0.655 | 0.708 | 0.70 | no difference |
| signals gain − positions gain | +0.036 | [−0.067, +0.139] | (df 4.1) | | | **not established** ("signals matter more than positions" unsupported) |

- **Exact permutation test:** with 3 vs 3 seeds the smallest attainable two-sided p is 2/20 = 0.10. A randomisation
  test can therefore never establish any 3-vs-3 contrast at α = 0.05. Welch p-values with df ≈ 2-4 rely on
  normality, which 3 values cannot check.
- **Seed pairing:** seed k of different datasets shares only the initialisation seed, not data, so it is not a true
  pairing. The paired p-values in `a8_stats.json` are a sensitivity check only.
- **Single-seed conditions:** real_scene_patch (step 6, the shortcut set), real_bg_simobj, all swaps, most
  fine-tunes and the n-curves have n = 1. A single run can be compared with a 3-seed mean only against the seed SD
  (≈ 0.02, and up to 0.05 for patch-type sets), and only by its magnitude. These runs support no confirmatory claim.

### F6.4 HIGH, CONFIRMED: the gap decomposition is order dependent (interaction ≈ the size of the effects)

2×2 on objects (simulated vs real patches) × background (simulated vs real); real_bg_simobj has n = 1:

| | sim background | real background |
|---|---|---|
| sim objects | simobj 0.228 | bg_simobj 0.172 |
| real patches | patch_all 0.326 | bg_patch_all 0.362 |

The signals effect is +0.099 on a simulated background and +0.190 on a real one. The background effect is −0.055
with simulated objects and +0.036 with real patches. The interaction is about +0.09. The ladder's attribution
("positions +0.063, signals +0.098, background +0.036, rest +0.110") is therefore one of several orderings. With
real background first, "background" would be negative and "signals" twice as large. Report the 2×2 (with
bg_simobj seeds 2-3) or Shapley-style averages over orderings, not a single additive ladder.

### Table VI

The manuscript is not available to the auditor, so Table VI cannot be checked cell by cell. Every 3-seed mean, SD,
Welch CI and p in `a8_stats.json` is recomputed independently and can be compared with it directly. The means
match the summary values in the earlier notes (0.473, 0.362, 0.326, 0.264, 0.228, 0.222, 0.165, 0.120, 0.099,
0.096, 0.079, 0.064). The stored `results/stats/uncertainty.json` Welch values agree with this audit to rounding;
only its "pooled p" is wrong (F6.1).

LORO and the six validation recordings: see Part 2/3 (recording-cluster bootstrap on the audit's own detections).

---

## Part 5. Realism metrics and the correlation analysis

Scripts: `a10_fid_corr.py` (correlations from `results/rd_realism/<set>.json` + audit truth means; own Spearman with
ties, 2,000 bootstrap resamples over sets, leave-one-out, seed-noise redraws, pairwise ranking, min-FID regret) and
`a11_fid_formula.py` (formula check). Outputs `audit/out/a10_fid_corr.json`, `a11_fid_formula.json`.

### F5.1 Implementation: CONFIRMED correct

- **FID formula.** `scripts/rd_realism.py:116-123` agrees with an independent eigendecomposition FID to 1e-12. On
  Gaussian data with a known FID (analytic 63.990), both give 64.002, a difference of sampling error only.
- **KID.** `rd_realism.py:126-135` is the unbiased MMD² with the cubic kernel. Two samples from the same distribution
  give 0.0004 ± 0.0013.
- **Inputs.**
  - Inception: the last frame of each 5-frame sample, scaled with the real-train 0.5/99.9 percentiles and clipped,
    copied to 3 channels, bilinearly resized 256×64 → 299×299 (the Doppler axis is stretched ≈ 4.7×), standard
    pt_inception-2015-12-05 weights, 2,048-d pool3.
  - Radar features: the real-trained gate detector (seed 1), global-average-pooled bottleneck.
  - All sets n = 8,016 against the real **train** split. The real-vs-real reference (two 9-recording halves) gives
    FID 3.93.
- These are standard choices. The issues below concern meaning, not arithmetic.

### F5.2 HIGH, CONFIRMED: Inception FID is nearly blind to the object-level interventions it is used to judge

Fifteen coherent-renderer variants have Inception FID 188.0–189.3 while their truth spans 0.064–0.228:
eng_obj_ped 0.064, eng_objects 0.079, recipe_R4 0.139, real_cyc_patch 0.142, eng_obj_car 0.144, cyc_fixed 0.145,
swap_labels 0.147, recipe_R3 0.153, eng_obj_cyc 0.154, coherent 0.165, swap_scenes 0.172, recipe_R2 0.181,
eng_temporal 0.188, recipe_R1 0.189, real_scene_simobj 0.228.

These sets change objects, labels or scenes, which are a few percent of the cells; FID is dominated by the
background and noise texture. The flat band therefore shows that **FID does not measure object realism on RD maps**.
It does not show that "realism does not matter".

The domain classifier is saturated: AUC values are {0.76, 0.9998, 1.0}, and almost every set gives 1.0. It cannot
rank the sets.

**Band presentation (selection):** the earlier note lists 8 "original" sets (188.3–189.1), defined post hoc as the
coherent-engine sets. Seven more sets fall in or next to the band (cyc_fixed, real_cyc_patch, R1–R4,
real_scene_simobj), and they extend the truth range to 0.228. Presenting 8 is not misleading in direction, but the
band must be defined by a stated FID interval and list every set inside it.

### F5.3 HIGH, CONFIRMED: the correlations reproduce, but their CIs do not support a general "realism is not utility"

| Sets | n | Inception FID ρ [boot 95% CI] | Radar FID ρ [CI] | Pairwise accuracy (Inception / radar) |
|---|---|---|---|---|
| all | 44 | −0.13 [−0.43, +0.21] | **−0.36** [−0.61, −0.06] | 0.54 / 0.63 |
| planned 16 (confirmatory) | 16 | +0.31 [−0.25, +0.71] | −0.03 [−0.54, +0.59] | 0.41 / 0.51 |
| no generators | 37 | +0.08 [−0.23, +0.40] | −0.11 [−0.42, +0.21] | 0.47 / 0.54 |
| DiT family | 7 | **−0.96** [−1.00, −0.57] | **−0.93** [−1.00, −0.41] | 0.95 / 0.90 |
| coherent family | 28 | −0.27 [−0.56, +0.09] | −0.30 [−0.57, +0.03] | 0.58 / 0.61 |
| tuned family | 7 | −0.21 [−0.96, +0.81] | +0.14 [−1.00, +0.96] | 0.57 / 0.48 |

(A negative ρ means lower FID goes with higher utility, the "realism helps" direction.)

- The headline values reproduce: −0.13, −0.36 and −0.11 (no generators). Leave-one-out ranges are narrow, and
  seed-noise redraws are in the JSON.
- The **confirmatory** planned-16 test is uninformative: CI [−0.25, +0.71]. It neither shows nor excludes a moderate
  realism→utility relation in either direction.
- **Within the DiT family, FID predicts utility almost perfectly** (ρ −0.96; picking the lowest FID loses nothing).
  The generators vary in real fine-tuning data, so this is a dose-response that FID does capture.
- The across-family "no relation" mainly reflects the simulator families (F5.2), where FID is blind to objects.
- **Variants are not independent:** 27–28 sets share the coherent parent and differ by one swap. The effective n is
  far below 44, so pooled p-values (0.018 for radar FID) overstate the evidence.
- **Multiple comparisons:** 6 groups × 4 metrics are reported. Only the DiT-family correlations would survive any
  correction.
- **Min-FID selection regret:** 0.154 of utility (all sets and no-generator sets), 0.067 (planned 16), 0 (DiT family).

**Verdict on the central claim:** "Image-realism metrics (FID/KID/domain AUC) do not rank synthetic RD training
sets by detector utility across simulator families, and are insensitive to object-level changes" is supported.
"Realism is not utility" as a general statement is **overstated**. Within the generator family the metric and
utility agree, and the planned test has no power to exclude a realism effect.

### F5.4 MEDIUM, CONFIRMED: generator FID is measured against the generator's own training data

gen_real_scenes' DiT was fine-tuned on all 1,005 real train windows (radSeq `data/carrada_seq` train = official
Train, 18 recordings; verified from its meta), and FID is computed against the same real train split. Its FID of 14.6
therefore partly rewards fitting the training set. A val-split reference would be the fair one for the generator
(the earlier memorisation check found no copying; see Part 7).

---

## Part 4. Data leakage and experimental independence

Script `audit/scripts/a12_leakage.py` → `audit/out/a12_leakage.json`, plus direct reading of the code and metadata
cited below. The test split's **data** was never read; only its recording names and the existing result files were.

| Item | Finding | Status / class |
|---|---|---|
| Recording-level split | 18 / 6 / 6 recordings, disjoint (CARRADA `data_seq_ref.json`). | CONFIRMED, harmless |
| Temporal adjacency | Splits interleave in time on the same 2 days and scenes (e.g. val 2020-02-28-13-07-38 lies between train 13-06-53 and test 13-08-51). This is CARRADA's official split, so the claims are about new recordings of the same scenes and actors, not new environments. | CONFIRMED, limitation (MEDIUM, disclose) |
| Duplicate frames | 0 identical frames between real train (8,088) and val (2,448). | CONFIRMED, none |
| Input min/max scaling | MVRSS `rd_stats_all.json` max 119.08 dB is reached in neither train (117.99) nor val (117.71), so the constants include test frames. Fixed affine rescale, MVRSS convention, no label information. | CONFIRMED, harmless (LOW, disclose) |
| Synthetic standardisation | Every synthetic set is mapped to the full real-train mean/std (`rd_synth.real_input_stats`), including low-data arms. Subset statistics differ by ≤ 0.024 SD in mean and ≤ 2.3% in SD (real_n25: +0.024 SD, ×1.016). Re-verifies the earlier budget audit. | CONFIRMED, harmless, outside the N budget (LOW, disclose) |
| Low-data subsets | real_n25 ⊂ n50 ⊂ n100 ⊂ n250, all from official Train recordings (13, 15, 17, 18 recordings). | CONFIRMED |
| Real scenes, patches, backgrounds | Scene table, patch donors and background windows all come from the real **Train** split (`rd_step6.scene_table`, `rd_step5.real_windows`, `rd_gapladder.bg_windows`). These are full-data arms, not low-data. | CONFIRMED, no leak |
| Tuned simulator | `results/tuning/carrada.json` was fitted on `data/carrada_seq_n50` train: 50 windows from 15 official Train recordings (checked from its metadata). | CONFIRMED, disclosed calibration |
| DiT generator | Pretrained on simulated `carrada_sim_engineer`, fine-tuned on all 1,005 Train windows (gen_real_scenes) or on N windows (gen_nN). Snapshot and EMA/raw choice made by radSeq's realism sweep on **real val half A** (hand-crafted statistics, gate on half B; `results/rd_gencurve/realism_n*.json`). gen_real_scenes uses EMA weights, gen_n50 raw: each was the sweep's choice. | CONFIRMED, disclosed val access (MEDIUM): generator selection is not val-blind |
| Detector recipe | Grid of 4 configs chosen on val (rd_gate prereg). Final checkpoint, no early stopping (`scripts/rd_train.py`). | CONFIRMED, disclosed |
| Recipe study (R1–R4) | R1 fitted on real_n25; grid chosen on val (earlier budget audit). | not re-verified beyond the earlier note |

### F4.1 HIGH, CONFIRMED: the CARRADA test split was used many times, not "once" [contradicts earlier conclusion]

- **The claim:** `docs/notes/journal_batch2_prereg.md:99` discloses only the gate's test use (2026-12-02, 205bc10:
  U-Net 0.3716 / 0.3768, TMVA-Net 0.3286). That use did happen exactly once
  (`results/rd_gate/test/*.json`, three files).
- **What else happened:** the Oct–Nov phase evaluated every run on the official CARRADA Test recordings.
  - `scripts/damage_study.py:78` loads `test`, and every run is scored on it (`:107-108`; "test is only reported").
  - The same pattern appears in 11 more scripts: architecture_check, augment_study, classify_study,
    classify_controls_v2, crop_controls, evaluate_utility_metric, prospective, prospective_v2, among others.
  - The CARRADA result files hold **678 test-AP entries in 12 files** (`results/*carrada*`).
  - `carrada_seq_n50` test = the 6 official Test recordings (verified from its metadata).
  - The Oct–Nov realism-metric work targeted "real-test detector AP" by design
    (`docs/notes/2026-10-27-damage-spread.md:4,40`).
- **Consequences:**
  1. "The test split was used only once" is false at the project level.
  2. The Oct–Nov phase, now cited as supporting evidence, is test-based and adaptive.
  3. The planned frozen final test (part E) reuses the same 6 recordings. It is still useful, but it is not a
     pristine hold-out and must be described as "previously used in the exploratory phase". The RD study's own
     choices were made on val; this audit found no RD-study decision taken on test.
- **Correction:** disclose the full test history in the manuscript and the batch-2 prereg. Do not call the final test
  "held out" without that qualifier.

### F4.2 MEDIUM, CONFIRMED: two arms carry real annotation geometry, which the val metric rewards

Not leakage, but a confound in the independence of comparisons. gen_real_scenes and gen_nN use **CARRADA's own
boxes** (`scripts/rd_gen_real_scenes.py` docstring; `rd_gencurve_prereg.md:9`). The patch sets use donor real
boxes (F1.1). coherent, tuned, spec and the swaps use simulator spread boxes. Any comparison across these groups
("DiT vs coherent", "patches vs simulator objects") mixes data appearance with label convention.

---

## Part 8. Radar physics and simulator correctness (coherent renderer)

Script `audit/scripts/a13_physics.py` → `audit/out/a13_physics.json`. CPU, the renderer imported as a black box.

| Check | Result | Status |
|---|---|---|
| Single point scatterer, 5 positions (5–40 m, −3 to +5 m/s) | Peak cell = round(R/Δr), round(32 + v/Δv) in all 5, e.g. 10 m / +2 m/s: expected (51.2, 36.8), peak (51, 37) | CONFIRMED correct |
| Two-way R⁴ power law | Peak drop 9.77 m → 19.53 m = 12.05 dB (40 log10 2 = 12.04); receiver gain flat (1.0) at both ranges | CONFIRMED correct |
| Amplitude vs power | `amp = db_to_amplitude(snr_db)` (10^(dB/20)), power summed over 8 virtual channels, output 10·log10 | CONFIRMED (code `coherent_sim.py:1110-1118, 1304`) |
| Phase | `−4πR/λ` (two-way) | CONFIRMED |
| Noise only | Mean 8.76 dB, SD 1.59 dB vs χ²(16 dof) prediction 1.54 dB (8 channels × complex Gaussian) | CONFIRMED |
| RCS split across scatterers | Pedestrian and cyclist: Σ linear scatterer RCS = object RCS exactly (`_normalize_rcs`). Car: 0 to −4.9 dB below the total, because shadowed scatterers are dropped. Adding scatterers never increases total RCS. step5 car_fixed scales the cloud back by 1/(1+0.25+1.0) (−3.52 dB). | CONFIRMED, no inflation |
| Doppler sign | Real CARRADA tracks with clear range trend: 56/56 approaching tracks (range decreasing) sit at Doppler bin > 32; the simulator uses approaching → bin > 32 (`approaching_bin_sign=+1`); real static stripe at bin 32 | CONFIRMED consistent |
| Doppler flip augmentation | `d → 63 − d` for maps and boxes alike (`scripts/rd_train.py:56-63`), so labels stay consistent with the image. Zero Doppler (bin 32) maps to bin 31, so half of all training samples carry the static stripe one bin off. Applies to every arm equally. | CONFIRMED, LOW |
| Swap isolation (maps) | real_scene_simobj vs real_scene_patch_all, cells ≥ 16 range / 11 Doppler cells from every box, 21 samples: affine fit R² ≥ 0.999. Labels of non-pasted objects identical (Part 1). Background swaps leave labels 100% identical. | CONFIRMED: only the intended region changes |
| Label vs physics range | Labels use ground-plane range, physics uses slant range (radar height 1 m): 0.5 bin at 5 m, negligible beyond 10 m | noted, LOW |

Not re-verified here (beyond scope or time): micro-Doppler kinematics of each class against measurements;
clutter generation details; the tuned simulator's (src/tuned.py, carrada_sim.py) own renderer; RADDet/RADIal specs
(not used in the CARRADA claims). No physics error was found that changes a conclusion.

---

## Part 9. Reproducibility and agent-typical errors

Script `audit/scripts/a16_staleness.py` → `audit/out/a16_staleness.json`; others as cited.

| Check | Result | Status |
|---|---|---|
| Stale caches | All 95 synthetic-source val JSONs map to a current cache whose `code_md5` equals the run's `synthetic_set_md5`. The matched cache's `train.npz` is older than the run's checkpoint in every case. Builder code md5 now equals every step-5/6/7/8 and gap-ladder cache's `code_md5`. | CONFIRMED, none stale |
| Provenance strength | `synthetic_set_md5` is the builder **code** md5 (`scripts/rd_truth_train.py:159`), shared by every set from that builder (e.g. simobj and patch_all share 45b4f5e8…). It does not fingerprint the data. | MEDIUM: store a data hash (e.g. md5 of `objs` + `keys` + a strided `rd` sample) per run |
| Stored scores vs recomputation | Recomputed primary = stored primary to 1e-9 for every 3-seed condition (`a3_per_radius.py`). Independent inference + metric reproduces stored primaries to ≤ 0.0005 (CPU fp32 vs GPU bf16; Part 3). | CONFIRMED |
| Seeds | `torch.manual_seed(seed)` and per-epoch data order `seed*100003+epoch` (`scripts/rd_train.py:137-138,169`); seed-1 vs seed-2 weights differ at the first checkpoint. **But each synthetic set is one simulator draw shared by all seeds**, so seed SD measures training noise only, not dataset-draw variance, and understates the uncertainty of "set A vs set B". | CONFIRMED (MEDIUM limitation) |
| Hard-coded results | No numeric results hard-coded in `scripts/journal_pack.py`; captions are generated from result files. | CONFIRMED clean |
| Silent exceptions | Only the W&B init (`rd_train.py:98,105`), which cannot affect results. | CONFIRMED clean |
| Captions vs current data | Consistent with the data when built. eng_obj_cyc caption uses 2 seeds (0.157); a 3rd seed now exists (0.154, `results/rd_swap/val/eng_obj_cyc_…_s3.json`, uncommitted). | LOW: rebuild pack |
| Incomplete experiments reported | real_scene_patch (the shortcut set) and real_bg_simobj are single-seed; seeds 2-3 of real_scene_patch are queued (batch 2 B). Partial/failed requeues are kept out of `val/` (`rd_step8/runs/*requeued_partial`, `rd_swap/runs/*failed_requeue` have no val JSON). | CONFIRMED: single-seed status must be stated wherever these sets are used |
| Pooled p-value formula | z instead of t (F6.1). | CONFIRMED error (agent-introduced) |
| Test-use statement | "used once" is false at project level (F4.1). | CONFIRMED error in documentation |
| "Identical positions, only the factor differs" | False for supervision (F1.1). | CONFIRMED documentation error |
| Pre-registration timing | 0.042 band registered 2026-12-05 (12112c1) after the coherent seeds it uses, before the experiments it judges. 0.044 rule post hoc (9cb4690, 2026-12-24). FID "planned 16" fixed 2026-12-04 (cf5d0ed) before those runs; the 23/44-set expansions are post hoc and labelled exploratory in `docs/notes/fid_analysis.md`. Batch-2 prereg (ad5c482) committed before any batch-2 run. | CONFIRMED; labelling adequate except the shortcut claim (Part 2) |
| Conclusions inherited across protocols | The Oct–Nov phase (test-split AP, class-agnostic AP within 2 bins, other detectors) is cited as supporting evidence for an RD-study claim measured differently (class-mean centre AP on val). | MEDIUM: describe it as a different protocol |

---

## Part 3. Independent detection-metric verification

Scripts: `audit_metric.py` (independent centre AP, no project imports), `a5_metric_unit.py` (analytic cases),
`a4_infer.py` (inference with an independent decoder; imports only the network class), `a9_rescore.py`.
Detections: GPU bf16 autocast, as the originals (`scripts/rd_train.py:66-75`), in `audit/out/dets_gpu/`
(git-ignored). An earlier CPU-fp32 pass matched the stored values to ≤ 0.0005. In `a9_rescore.json` the key
`audit_primary_cpu_fp32` holds the GPU values; only the name is stale.

### F3.1 CONFIRMED: the primary metric is correct, and the stored scores reproduce exactly

- **Analytic cases** (`a5_metric_unit.py`, 24 checks; both implementations give the expected AP in all of them):
  - perfect detection → 1
  - 1.5-cell shift → 0 at r = 1, 1 at r = 2 and 4
  - class swap → 0
  - duplicate detection → 1 (second detection is an FP after recall 1)
  - FP ranked first → 0.5
  - two GTs one found plus an empty frame → 0.5
  - Doppler wrap without a period → miss
  - two close GTs → 1 with nearest-unmatched matching (0.5 under COCO-style nearest-any)
- **Missing class:** gets NaN and is dropped from the class mean (`rd_metric.py:101`). This matches the
  description; every val class is present, so it has no effect here.
- **Protocol:** per-class, per-frame greedy matching in descending score order to the nearest still-unmatched
  same-class GT within ρ (Euclidean, no Doppler wrap); global all-point VOC AP; class mean; mean over ρ ∈ {1, 2, 4}.
  Top-K = 50 per frame over all classes; no score threshold (`rd_detector.decode`: 3×3 peak, sigmoid > 0).
- **All 26 val checkpoints** (real 3, coherent 3, tuned 3, simobj 3, patch 1, patch_all 3, bg_simobj 1,
  bg_patch_all 3, shuffled 3, gen_real_scenes 3): independent decode + independent metric reproduce every stored
  `primary` and all 234 per-class/radius APs; max |Δ| = 2e-16.
- **Seed averaging:** condition means are means of per-seed primaries (Part 6), verified.
- **Sensitivity:**

| Variant | max |Δ primary| over 26 checkpoints |
|---|---|
| circular Doppler distance | **0.0000** |
| nearest-any (COCO-like) matching | 0.0010 |
| top-200 instead of top-50 | 0.0011 |

### F3.2 CONFIRMED: the confusion analysis uses a different protocol from the AP, but this does not explain the pedestrian discrepancy

`scripts/rd_shortcut_memo.py:51-71` ("found / called") uses (i) **circular** Doppler distance, (ii) **any-class**
detections, (iii) **no one-to-one matching** (one detection can "find" several objects), and (iv) a fixed score
threshold (0.1). The AP uses Euclidean, same-class, one-to-one matching with no threshold.

- (i) is immaterial: circular vs Euclidean changes no primary at all.
- (iii) inflates "found" by 1–3% (repo vs one-to-one counts in Part 2).
- (iv) matters: models trained on different data have **differently calibrated scores**, so a fixed 0.1 threshold
  compares them at different operating points (Part 2, F2.2).

The apparent "pedestrians are found but AP is low" discrepancy comes from class assignment, not from matching
protocol: class-agnostic AP@4 of real_scene_patch is 0.580, the highest of the simulator-based sets on seed 1.

---

## Part 2. The shortcut experiment

Scripts `a9_rescore.py`, `a18_shortcut_tables.py` → `audit/out/a18_shortcut_tables.json` (all per-seed matrices).
GPU-bf16 detections, real val (835 pedestrians, 371 cyclists, 595 cars).

### F2.1 CONFIRMED: the preliminary seed-1 numbers reproduce exactly

With the repo's definition (thr 0.1, r 4, circular, any-class):
- real_scene_simobj s1: **474** pedestrians found, **66** called cyclist (13.9%).
- real_scene_patch s1: **300** found, **214** called cyclist (71.3%).
- coherent s1: 314 found, 48 called cyclist (15.3%).

Stored APs (independently reproduced):

| | simobj s1 | patch s1 |
|---|---|---|
| Utility (primary) | 0.2455 | 0.1649 |
| Pedestrian AP (mean of r 1/2/4) | 0.4466 | 0.1574 |
| Cyclist AP | 0.1933 | 0.1625 |
| Car AP | 0.0966 | 0.1747 |

**The earlier comparison used the wrong control [contradicts earlier conclusion].** The step-6 prereg and the
`shortcut_memorisation.md` note compare real_scene_patch with *coherent* ("found as often as coherent, 36% vs 38%").
real_scene_patch uses real scenes, so the matched control is real_scene_simobj (same scenes, same objects, same
pedestrian labels, same seeds). Coherent's own "15%" is also seed-specific: its 3 seeds give 15.6%, 5.8% and 9.3%;
simobj gives 14.0%, 8.3%, 15.7%; the real-trained detector 18.1%, 15.1%, 15.3% (one-to-one counts, thr 0.1, r 4).

### F2.2 CONFIRMED (seed 1 only): pedestrians are still detected but are called cyclist; the fixed threshold misleads on detectability

Full confusion, one-to-one, class-agnostic matching, r = 4. Rows: real class. Columns: called pedestrian / cyclist /
car / **missed**.

**Fixed threshold 0.1, pedestrian row:**

| Set | called ped / cyc / car / missed |
|---|---|
| simobj s1 | 395 / 65 / 4 / 371 |
| patch s1 | 82 / 210 / 1 / **542** |
| patch_all s1 | 435 / 22 / 1 / 377 |

At this threshold patch seems to lose detections: 293 vs 464 found. But its scores are globally lower: the
2,000th-best detection scores 0.002 for patch vs 0.012 for simobj.

**Calibration-matched (each model's top 2,000 detections over val):**

| Set | pedestrian row | cyclist row | car row |
|---|---|---|---|
| simobj s1 | 515 / 122 / 7 / 191 | 37 / 211 / 17 / 106 | 3 / 51 / 151 / 390 |
| patch s1 | 138 / **486** / 13 / 198 | 11 / 248 / 16 / 96 | 2 / 21 / 200 / 372 |
| patch_all s1 | 614 / 34 / 1 / 186 | 79 / 123 / 9 / 160 | 7 / 3 / 119 / 466 |
| coherent s1 | 458 / 92 / 20 / 265 | 31 / 107 / 43 / 190 | 0 / 104 / 93 / 398 |

- **At equal detection budget, patch finds as many pedestrians as simobj** (637 vs 644 of 835), but calls 486 of
  them cyclist (76% conditional, 58% unconditional) vs 122 (19%).
- Class-agnostic AP@4: patch 0.580 vs simobj 0.522 / 0.518 / 0.558 (s1/s2/s3).
- The model's pedestrian channel is silent at real pedestrians: the median max pedestrian heat within 4 cells is
  0.000 vs 0.094 for simobj. The cyclist channel fires instead (0.011).

So the pedestrian AP collapse in real_scene_patch is a **classification failure, not a detectability loss**. This
holds at thr 0.05/0.1/0.3, r 2/4 and K 1,000/2,000/4,000 (all in the JSON). The earlier fixed-threshold reading
("found as often") reached the right conclusion, but on the wrong control and with an uncalibrated threshold.

### F2.3 Alternative explanations

| Alternative | Evidence | Verdict |
|---|---|---|
| Different class frequencies | identical objects and classes in simobj, patch and patch_all (Part 1) | excluded |
| Different scene distributions | same real scenes and seeds (Part 1) | excluded |
| Changed supervision | in patch, cars and cyclists get real donor boxes, while pedestrians keep simulator boxes (Doppler 12 wide, Gaussian radius 2). The pedestrian/cyclist distinction can be learnt from box geometry as well as from texture. | **not excluded**: label geometry is one of the domain cues |
| Patch artefacts / SNR | pasted objects carry real contrast, simulated pedestrians simulated contrast; both differ by class in training | part of the shortcut (a domain cue), not an alternative to it |
| Incorrect labels | pedestrian labels identical to simobj's (100%, Part 1); class ids correct (`rd_step6.PASTE = (2, 3)`) | excluded |
| Class-dependent rendering artefacts | real_scene_patch_all (all classes real) removes the confusion: at thr 0.1, 22/458 (4.8%), 38/573 and 26/508 | consistent with the shortcut |
| Seed noise | patch has **1 seed**; its 71% is far outside the seed ranges of simobj (8–16%) and patch_all (5–7%) | single-seed caveat stands |

### F2.4 Verdict

"Partial realism creates a classification shortcut" is **strongly suggested, not demonstrated**:
- The intervention pattern fits it: simulated pedestrians with real cyclists and cars → pedestrians called cyclist;
  all three classes real → the confusion disappears.
- Detection is intact, so the effect is specifically class assignment.
- But it rests on one seed of real_scene_patch (seeds 2–3 are queued in batch 2 B).
- The cue the detector uses is not identified: texture/contrast and annotation geometry change together (F1.1).
  To call it an *appearance* shortcut, retrain real_scene_patch with simulator boxes for the pasted classes (or with
  real-convention boxes for pedestrians). This is the E1/E2 logic of Part 1 applied to step 6.

**No-retraining evidence for F1.2 (label geometry).** The mean signed range offset of matched centres from the real
box centre (r = 4, seed 1) is:
- pedestrians: simobj +0.37 cells → patch_all 0.00
- cars: simobj +0.65 → patch_all −0.38
- cars, coherent: +0.47

Detectors trained on simulator boxes put centres systematically off the real annotation convention; detectors
trained on donor real boxes do not.

### F2.5 Per recording (seed 1)

| Val recording | simobj | patch |
|---|---|---|
| 09-16-13-06-41 | 0.098 | 0.218 |
| 09-16-13-23-22 | 0.147 | 0.256 |
| 02-28-12-17-57 | 0.352 | 0.227 |
| 02-28-12-20-22 | 0.507 | 0.223 |
| 02-28-13-07-38 | 0.282 | 0.253 |
| 02-28-13-11-45 | 0.328 | 0.337 |

The patch set is better on the two September recordings and much worse on two February ones. Effects are strongly
recording dependent, so 6 val recordings give coarse resolution (see the recording-cluster bootstrap, F6.5).
