# Independent audit: "Realism Is Not Utility" (CARRADA RD study)

Branch `audit`, forked from `benchmarks` @ 82da40a (2026-12-26). The auditor is the same agent (Claude) that wrote much of
the pipeline in earlier sessions, so **every conclusion in that agent's earlier notes is treated as an unverified
claim**; where this audit contradicts one, it says so (tag **[contradicts earlier conclusion]**).

Rules followed:
- No existing code, data, result or manuscript file was modified.
- Analysis ran on CPU. The session's own GPU was used for inference only (Part 3 re-detection of 26 val checkpoints),
  after Ari allowed it; an earlier CPU-fp32 pass agreed to ≤ 0.0005.
- No training, no dataset regeneration; the test split was never read; no job was touched.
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

### F6.5 MEDIUM, CONFIRMED: recording-level uncertainty (6 val recordings) is comparable to seed uncertainty

Scripts `a17_recording_bootstrap.py` and `a17b_bootstrap_real.py` (the gate runs are named without a set prefix, so
a17 skipped that pair) → `out/a17_recording_bootstrap.json`, `out/a17b_recording_bootstrap_real.json`. Method:
- Each detection's TP flag is fixed from the audit's own GPU detections (Part 3).
- The val AP is recomputed with recordings re-weighted:
  - a cluster bootstrap, 2,000 resamples of the 6 recordings
  - leave-one-recording-out (LORO)
- The unweighted values equal the stored primaries (e.g. real 0.4561 / 0.4746 / 0.4875).
- This varies the **val recordings at fixed models**. Seed variance is in F6.3; neither analysis includes the other.

| Contrast (B − A), seed means | seeds | Δ | Recording-bootstrap 95% CI | P(boot ≤ 0) | LORO range (6 folds) | Sign stable |
|---|---|---|---|---|---|---|
| bg_patch_all → real | 3/3 | +0.110 | [+0.080, +0.160] | 0.000 | +0.095 … +0.119 | yes |
| simobj → patch_all | 3/3 | +0.099 | [+0.034, +0.152] | 0.001 | +0.078 … +0.122 | yes |
| coherent → simobj | 3/3 | +0.063 | [+0.010, +0.101] | 0.013 | +0.049 … +0.081 | yes |
| shuffled → patch_all | 3/3 | +0.062 | [+0.017, +0.115] | 0.001 | +0.044 … +0.100 | yes |
| coherent → gen_real_scenes | 3/3 | +0.057 | [−0.008, +0.161] | 0.047 | +0.029 … +0.080 | yes |
| tuned → coherent | 3/3 | +0.045 | [−0.098, +0.086] | 0.088 | +0.030 … +0.057 | yes |
| patch_all → bg_patch_all | 3/3 | +0.036 | [−0.007, +0.078] | 0.084 | +0.005 … +0.044 | yes |
| simobj → patch (step 6) | 3/1 | −0.063 | [−0.111, +0.137] | 0.915 | −0.084 … −0.040 | yes |

**Reading:**
- **LORO sign stability is a weak criterion.** Every pair keeps its sign in all 6 folds, including the three whose
  recording-bootstrap CI spans zero. Dropping one of six recordings perturbs little, while resampling recordings
  shows that tuned → coherent, coherent → gen_real_scenes and patch_all → bg_patch_all depend on which recordings
  are in val.
- **This does not contradict my earlier statement** ("every |Δ| ≥ 0.042 keeps its sign in all 6 LORO folds", `docs/notes/loro.md`).
  It reproduces. But the conclusion drawn from it, that those contrasts are robust to recording choice, is too
  strong for tuned → coherent and coherent → gen_real_scenes **[contradicts earlier conclusion]**.
- **simobj → patch_all** is stable across recordings (CI excludes 0) but not across seeds (F6.3, patch_all SD 0.052).
- **shuffled → patch_all** is in the same position.
- So for both, the uncertainty is dominated by training seeds, and confounding (F1.1/F1.3) remains the larger issue.
- **Caveats:** with 6 clusters the bootstrap has few distinct resamples, and percentile CIs are unstable (the
  tuned → coherent CI is asymmetric for this reason). A combined seed × recording analysis (e.g. a mixed model on
  per-recording APs) is the correct test. It needs no GPU: the per-recording APs are in `a9_rescore.json`.

### Table VI

The manuscript is not available to the auditor, so Table VI cannot be checked cell by cell. Every 3-seed mean, SD,
Welch CI and p in `a8_stats.json` is recomputed independently and can be compared with it directly. The means
match the summary values in the earlier notes (0.473, 0.362, 0.326, 0.264, 0.228, 0.222, 0.165, 0.120, 0.099,
0.096, 0.079, 0.064). The stored `results/stats/uncertainty.json` Welch values agree with this audit to rounding;
only its "pooled p" is wrong (F6.1).

LORO and the six validation recordings: F6.5.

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
| Stored scores vs recomputation | Recomputed primary = stored primary to 1e-9 for every 3-seed condition (`a3_per_radius.py`). Independent inference + metric reproduces stored primaries exactly with GPU bf16 as the originals (max 2e-16), and to ≤ 0.0005 with CPU fp32 (Part 3). | CONFIRMED |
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

## Part 7. Generator and low-data experiments

Scripts: `a14_generator.py` (paired signal check, no detector), `a14b_copy_baseline.py`, `a15_common_cause.py`,
`a15b_distance_to_real.py` (post hoc). Outputs in `out/a14_generator.json`, `out/a14b_copy_baseline.json`,
`out/a15_common_cause.json`, `out/a15b_distance_to_real.json`. All CPU. Bug fixed during the audit: A14/A15 first
opened the npz with `mmap_mode`, which does not memory-map npz members, so every frame re-read the whole array;
fixed by loading each array once. No numbers were produced by the slow version.

### F7.1 CONFIRMED: the intended generator checkpoints were loaded; no historical set leaks in

| Set | Checkpoint (info.json) | Weights | = realism-sweep "chosen" | ckpt older than set |
|---|---|---|---|---|
| gen_real_scenes | radSeq carrada_ft_p16/epoch_0032 | EMA | n/a (fixed in prereg) | yes (10-26 vs 12-20) |
| gen_n25 | rd_gencurve/dit/n25/epoch_0096 | EMA | yes | yes |
| gen_n50 | radSeq carrada_ft50_p16/epoch_0032 | raw | yes | yes (10-27 vs 12-22) |
| gen_n100 | rd_gencurve/dit/n100/epoch_0160 | raw | yes | yes |
| gen_n250 | rd_gencurve/dit/n250/epoch_0275 | raw | yes | yes |
| gen_simscenes_n50 / n100 | same as gen_n50 / gen_n100 | raw | yes | yes |

- Conditioning was checked on 2,500 sampled frames (500 per real-scene set): each generated sample's label list is
  identical to that of the real train frame named in its key (0 mismatches). gen_nN draws only the N windows' object lists
  (`rd_gen_real_scenes.spec`, cache `carrada_seq_n<N>`), so the low-data arms use no labels beyond N. This matches the repo's
  budget audit.
- Staleness (A16, Part 9): no truth or fine-tune run uses a superseded cache.
- **LOW.** The snapshot was chosen by the realism sweep at **250** DDIM steps, but the sets were drawn at **100** steps
  (`info.json` sampler_steps 100; `rd_gen_real_scenes.py --steps` default 100). The selected snapshot was never checked
  at the step count actually used.
- Every generated set is affine-mapped to the full real-train mean/std (2 scalars), as the simulators are. This is the same
  for every arm and is not a source of difference.

### F7.2 HIGH, CONFIRMED: the generated maps do not reliably contain the requested objects where the labels say

This is a paired, detector-free check. Each generated sample is compared with the real frame that conditioned it.

- **Contrast:** box max − median of a 6-cell ring.
- **Missing:** contrast below the 5th percentile of the paired real objects of that class, so the real rate is 5% by
  construction.
- **Displacement:** distance between the in-box peak of the generated frame and that of the real frame.

500 samples per set.

| Set (truth) | Missing ped / cyc / car | Car peak displaced > 4 cells | Car peak − box centre (range), gen vs real | Ped range spread, gen vs real | Off-box peaks per frame, gen vs real | Map r vs source |
|---|---|---|---|---|---|---|
| gen_n25 (0.028) | 1% / 4% / 27% | 55% | −1.5 vs −5.0 | 2 vs 3 | 0.25 vs 4.29 | 0.41 |
| gen_n50 (0.137) | 43% / 34% / 45% | 58% | −1.8 vs −4.9 | 6 vs 2 | 1.53 vs 3.06 | 0.66 |
| gen_n100 (0.193) | 31% / 12% / 37% | 24% | −1.6 vs −3.2 | 5 vs 3 | **5.78 vs 2.05** | 0.75 |
| gen_n250 (0.235) | 12% / 12% / 24% | 16% | −2.7 vs −3.8 | 3 vs 3 | 1.70 vs 2.65 | 0.78 |
| gen_real_scenes (0.222) | 18% / 17% / 33% | 43% | −1.9 vs −4.1 | 4 vs 3 | 1.78 vs 3.44 | 0.74 |

**What fails, by item:**

- **Missing objects:** 12–45% per class, against 5% for real. Cars are worst in every set.
- **Displacement and label-to-signal mismatch, cars:**
  - The generated car peak sits about 2 cells closer to the box centre than in the source real frame, in every set.
  - 16–58% of car peaks move more than 4 cells.
  - The labels are CARRADA's real boxes (F4.2), so the supervision is systematically off the generated signal for cars.
- **Extent:** at N = 50 and 100, generated pedestrians are smeared in range (median -6 dB run 5–6 cells vs 2–3 for
  real) and weak (A15: 12.6–15.8 dB above floor vs 23.3 for real).
- **Hallucinations:**
  - gen_n100 has 2.8× the real number of strong off-box local maxima (above the real off-box 99.9th percentile, more than 4 cells from any box).
  - gen_n25 is the opposite: almost clutter-free (0.25 vs 4.29 per frame).
- **Memorisation / copying:** none beyond the scene.
  - Real-vs-real baselines (A14b): temporal neighbour t−1 r = 0.78, random frame of the same recording 0.72, random train frame 0.67.
  - Generated-vs-source r is 0.66–0.78 for N ≥ 50, so the generator follows the conditioning scene no more closely than a real frame one step apart.
  - gen_n25 (0.41) is less similar to its source than a random real frame is. Its maps are structurally unlike real ones.
- **Temporal:** the median frame-to-frame peak jump is larger than real for cyclists and cars in every set:
  - cars 2–3 vs 2.0–2.2 cells
  - cyclists 1.4–2 vs 1.0–1.4 cells

**Not tested:**

- **Class consistency:** the DiT has no class input, and without a classifier class identity cannot be measured from
  the signal (INCONCLUSIVE).
  - Per-class signal statistics show that class signatures are not preserved at low N (gen_n50: pedestrians 12.6 dB and 5×3 cells vs real 23.3 dB and 3×2).
  - Cyclists are preserved.
- **Patch artefacts:** not tested (the DiT draws whole maps; patch-size seams were not checked).

**Affected claims:** any statement that the generator "renders the requested objects" or that gen sets are
"realistic scenes with correct labels". FID 8–17 for the best sets coexists with 12–37% missing objects. This is
another instance of F5.2: whole-map realism does not see object-level failures.

### F7.3 HIGH, CONFIRMED (stored results), single seed: generator pretraining is worse than real-only at every N

Real-N fine-tune, 5,000 steps, real val primary (`results/rd_gencurve/val/ft_*`):

| N windows | a real-only | b coherent → real | c gen_nN → real | d gen_simscenes_nN → real | c − a | b − a |
|---|---|---|---|---|---|---|
| 25 | 0.170 | 0.211 (3 seeds, SD 0.005) | 0.126 | – | −0.044 | +0.041 |
| 50 | 0.182 | 0.265 | 0.141 | 0.230 | −0.041 | +0.083 |
| 100 | 0.228 | 0.269 | 0.190 | 0.219 | −0.039 | +0.041 |
| 250 | 0.314 | 0.339 | 0.231 | – | −0.082 | +0.025 |

- **Seeds:** c < a at all four N, and b > a at all four, but each cell except b at N = 25 is one seed.
  - Sign test 4/4: two-sided p = 0.125.
  - The fine-tune seed SD seen at b, N = 25 (0.005) is far below the truth-test seed SD (0.019). If it holds for other
    arms, the 0.04 differences are many SDs. **This is not established.**
- **Unequal optimisation budgets:** a gets 5,000 steps from random init; b, c and d get 50,000 pretraining steps plus
  5,000 fine-tuning steps.
  - c < a *despite* c's larger budget, so the generator's negative transfer is not a budget artefact.
  - b > a could partly be "any pretraining helps". No uninformative-pretraining control exists (e.g. pretrain on
    shuffled-label or noise maps, then fine-tune), and a is not under-trained: 5,000 steps is 1,600 epochs at N = 25.
- **Val-informed snapshots (budget_audit.md):** the repo says the val-informed snapshot "can only help c and d".
  - **Not verified.** The snapshot was chosen by realism, not detection, and F5.2/F7.4 show realism does not track
    detection within a family once N is fixed.
  - So c's deficit is not provably conservative. It is simply unaffected by any detection-based selection.
  - d's gain at N = 50 (+0.048) is not val-blind, as the repo note says.
- **Fairness of the comparison:**
  - In real-data budget the comparison is fair: every arm fine-tunes on the same N windows, and the generator sees only
    those N windows' maps and labels.
  - It is not fair in pretraining information: the DiT was pretrained on simulator maps (`carrada_pre_p16`) and then saw
    the N real maps, so c uses strictly more information than a or b.

### F7.4 Ari's common-cause hypothesis for the DiT-family FID-utility correlation (Part 7 addition)

**(a) Object signal at the labelled positions** (A15).
- Box-convention-free: peak = max within 2 cells of the box centre; floor = median of an 8–14-cell annulus with the
  zero-Doppler stripe excluded; extent = −6 dB run through the peak; contrast = peak − frame median.
- Up to 800 frames per set.
- Each cell: peak above floor (dB), extent range × Doppler (cells).

| Set | N | ped | cyc | car | class mean | truth | Inception FID |
|---|---|---|---|---|---|---|---|
| real train | – | 23.3, 3×2 | 21.8, 3×2 | 20.5, 4×2 | 21.9 | – | – |
| coherent | 0 | 18.2, 2×2 | 19.8, 2×2 | 13.7, 3×2 | 17.2 | 0.165 | 189.0 |
| gen_n25 | 25 | 31.1, 2×2 | 29.7, 2×2 | 27.6, 2×2 | 29.5 | 0.028 | 80.8 |
| gen_n50 | 50 | 12.6, 5×3 | 21.3, 3×2 | 12.0, 4×3 | 15.3 | 0.137 | 61.0 |
| gen_simscenes_n50 | 50 | 20.7, 6×1 | 11.4, 4×3 | 9.6, 5×3 | 13.9 | 0.175 | 62.6 |
| gen_n100 | 100 | 15.8, 4×3 | 24.0, 3×3 | 18.8, 4×2 | 19.5 | 0.193 | 16.7 |
| gen_simscenes_n100 | 100 | 24.3, 4×1 | 19.6, 4×2 | 18.0, 4×2 | 20.6 | 0.222 | 16.4 |
| gen_n250 | 250 | 20.5, 3×3 | 22.4, 3×2 | 19.4, 5×2 | 20.8 | 0.235 | 8.5 |
| gen_real_scenes | 1,005 | 23.6, 3×3 | 24.3, 3×2 | 19.7, 4×2 | 22.5 | 0.222 | 14.6 |

Contrast vs the frame median equals peak-above-floor to within 1 dB in every cell (the floor is about the frame
median), so it carries no separate information.

**(b) Correlations over the 7 DiT sets** (Spearman; 95% CIs from Fisher z and from a 4,000-resample bootstrap over sets).
- Utility n is 3 seeds for gen_real_scenes and 1 seed for the other six.

| Quantity | ρ with utility | Fisher CI | Bootstrap CI | ρ with log N | Partial ρ given log N (Fisher CI) |
|---|---|---|---|---|---|
| Inception FID | −0.96 | [−0.99, −0.77] | [−1.00, −0.70] | −0.95 | −0.66 [−0.96, +0.32] |
| Radar FID | −0.93 | [−0.99, −0.58] | [−1.00, −0.57] | −0.95 | −0.32 [−0.90, +0.66] |
| log N | +0.95 | [+0.67, +0.99] | [+0.69, +1.00] | 1 | – |
| Peak above floor (class mean) | +0.18 | [−0.66, +0.82] | [−0.65, +1.00] | +0.22 | −0.09 [−0.84, +0.78] |
| Weak objects (< 3 dB) | +0.04 | [−0.74, +0.77] | – | −0.07 | +0.32 |
| Doppler extent | −0.47 | [−0.90, +0.43] | – | −0.48 | −0.06 |
| *Post hoc:* object distance to real (class-mean \|Δ peak\| dB) | −0.86 | [−0.98, −0.29] | [−1.00, −0.41] | −0.93 | +0.16 [−0.75, +0.86] |

- FID given object strength: partial −0.96. FID given object distance-to-real: −0.88. Object distance given FID: +0.39.

**(c) FID at fixed N:**

| N | gen_nN (FID, truth) | gen_simscenes_nN (FID, truth) | Does FID order them correctly? |
|---|---|---|---|
| 50 | 61.0, 0.137 | 62.6, 0.175 | **no** (higher FID, higher truth) |
| 100 | 16.7, 0.193 | 16.4, 0.222 | yes, but ΔFID = 0.3 (2%) |

- At fixed N the FIDs differ by 2–3%, while truth differs by 0.03–0.04 (one seed each; 2·SE of a 1-vs-1 difference
  ≈ 0.055 at seed SD 0.0195, so neither truth difference is established).
- One pair is concordant and one discordant. **FID carries no demonstrated ranking information once N is fixed.**

**(d) Verdict.**
- The evidence supports **"FID and usefulness both improve with more real fine-tuning data"**. It does **not** support
  "FID predicts usefulness":
  - Across the 7 sets, log N alone predicts utility as well as FID does (ρ +0.95 vs −0.96).
  - FID is almost a monotone function of N (ρ −0.95).
  - Controlling for N leaves a partial ρ of −0.66 whose CI spans zero (n = 7, 4 distinct N values).
  - At fixed N, FID does not separate the sets.
- **Ari's specific mediator, object strength (peak above local floor, extent, contrast), is not supported.**
  - It does not track utility (ρ +0.18, CI spanning −0.66 to +0.82).
  - The set with the strongest, most compact objects (gen_n25, 29.5 dB) is the least useful.
  - A post hoc variant, closeness of the object signal to real, tracks utility (−0.86), but it is just as collinear
    with N (−0.93) and with FID (+0.93). n = 7 cannot separate it from FID or N.
  - The paired check (F7.2) suggests the label-to-signal alignment (missing and displaced cars) is the more plausible
    mediator, but it was measured on only the 5 real-scene sets and is also confounded with N.
- **Contradicts my earlier Part 5 reading.** F5.3 reported the DiT-family ρ = −0.96 [−1.00, −0.57] as the one
  family where FID ranks utility. That correlation reproduces, but it should not be presented as evidence that FID
  measures usefulness. It is a common-cause (N) association.
- **Minimum test that would decide it** (generation only, no new generator training): at a fixed N, draw several sets
  from different snapshots or sampler step counts of the same DiT. That spreads FID at constant N. Then check whether
  truth follows FID. This needs truth-test training per set, which is out of scope for this audit.

### F7.5 What can and cannot be concluded about generative data here

**Can be concluded** (as stated, with single-seed caveats):
- With this DiT (no class conditioning, labels taken from the conditioning frames), generated data used as pretraining
  did not beat real-only fine-tuning at any N from 25 to 250 windows, and it trailed coherent-simulator pretraining.
- Used alone, generated data improves with N (truth 0.028 at N = 25 to 0.235 at N = 250) and exceeds the coherent simulator (0.165,
  3 seeds) from N = 100 on (single seeds).

**Cannot be concluded:**
- **"Generative AI is not useful for radar detection."**
  - One architecture and one conditioning scheme were tested.
  - Objects are missing or displaced in 12–45% of cases (F7.2), so the supervision is partly wrong.
  - Snapshots were chosen by realism at 250 steps but sampled at 100 (F7.1).
  - Single seeds were used.
  - These are fixable generator and labelling defects, not a property of generative data.
- **"FID predicts usefulness among generators"** (F7.4).
- **"d (DiT on simulator scenes) helps"**: it is not val-blind, and it has one seed.

**Possible causes of the poor transfer, and their status:**

| Cause | Status |
|---|---|
| Label-to-signal mismatch (missing or displaced objects, cars worst) | supported (F7.2) |
| Generator underfitting at low N (weak, smeared pedestrians at N = 50/100; clutter-free maps at N = 25) | supported |
| Insufficient scene diversity (N lists repeated 2,004/N times: 80× at N = 25) | plausible, untested |
| Memorisation | not found |
| Incorrect conditioning | excluded (0 label mismatches) |
| Checkpoint errors | excluded |
| Normalisation | same for all arms |
| Class ambiguity | untested |
| Sampler and diffusion-parameterisation code | not audited (radSeq code; outside this repo) |

**Retraining needed for the generator claims:** ≥ 3 seeds for arms a and c at two N values (fine-tunes only, 5,000 steps each,
≈ 0.2–0.5 GPU-h per run). No generator retraining is needed for the conclusions above.

---

# Final deliverables

## A. Findings summary (most severe first)

GPU-h estimates: ≈ 2.2 GPU-h per 50k-step truth run and ≈ 0.25 per 5k-step fine-tune (repo estimate,
`docs/notes/budget_audit.md`).

| ID | Sev. | Status | Where | Affected claims | Retrain? | Minimum correction |
|---|---|---|---|---|---|---|
| F1.1 | CRITICAL | CONFIRMED | `src/rd_step5.py:205-226,250-258`, `rd_step6.py:117-128`, `rd_step7.py:107-118`, `rd_gapladder.py:75-83` | "identical positions, only the factor differs"; signals +0.098; 0.228 → 0.326 from appearance; shortcut | yes: E1, E2 (3 seeds each, ≈ 13 GPU-h) | state that patch sets inherit donor boxes; run E1/E2; report the 2×2 |
| F1.2 | HIGH | CONFIRMED | stored per-radius APs (`a3_per_radius.py`) | 0.228 → 0.326 from appearance | via E1/E2 | report per radius; pedestrian gain = localisation |
| F1.3 | HIGH | CONFIRMED | `src/rd_gapladder.py:107-117` | "real signals must match their positions" | optional E3 (≈ 6.6 GPU-h) | withdraw, or rerun with fixed supervision |
| F7.4 | HIGH | CONFIRMED | `a15`, `a15b`, `a10` | DiT-family ρ = −0.96 as evidence that FID measures usefulness | no | reframe as an N-driven (common-cause) association |
| F7.2 | HIGH | CONFIRMED | `a14`, cached `dit_gen/*/train.npz` | "generator renders the requested objects"; label quality of gen sets | no (disclose) | report missing and displacement rates; car label offset |
| F7.3 | HIGH | CONFIRMED (1 seed) | `results/rd_gencurve/val/ft_*` | low-data curve (fig7) | seeds 2–3 of a and c at 2 N (≈ 2 GPU-h) | add seeds; state the budget asymmetry |
| F2.4 | HIGH | CONFIRMED (1 seed) | `a9_rescore.py`, `a18` | "partial realism creates a classification shortcut" | patch seeds 2–3 (queued) + a box-controlled patch (≈ 11 GPU-h) | use simobj as control; "suggests"; calibration-matched confusion |
| F6.1 | HIGH | CONFIRMED | `scripts/rd_uncertainty.py:103` | every "pooled p" | no | Student t / Welch |
| F6.2 | HIGH | CONFIRMED | `a8_stats.py` | 0.044 "matters" rule, fig8 band | no | per-contrast Welch CIs; drop the fixed band for 3-vs-3 |
| F6.3 | HIGH | CONFIRMED | `a8_stats.py` | tuned < coherent, signals, shuffle, background effects | for the key contrasts, more seeds | report CIs + Holm; label the rest suggestive |
| F6.4 | HIGH | CONFIRMED | `a8_stats.py` | additive gap ladder (fig3) | bg_simobj seeds 2–3 (≈ 4.4 GPU-h) | report the 2×2 or Shapley averages |
| F5.2 | HIGH | CONFIRMED | `a10`, `a11` | FID as a judge of object-level changes | no | state FID's insensitivity |
| F5.3 | HIGH | CONFIRMED | `a10_fid_corr.py` | fig2 "realism scores do not predict" | no | give CIs; radar FID −0.36 [−0.61, −0.06] is a weak *positive* realism–utility link, driven by the DiT sets |
| F4.1 | HIGH | CONFIRMED | `scripts/damage_study.py:78` + 11 scripts | "test used once" | no | correct the statement; the RD claims themselves are val-only |
| F3.2 | MEDIUM | CONFIRMED | `scripts/rd_shortcut_memo.py:51-71` | "15% of pedestrians called cyclist", fig5 counts | no | one-to-one, calibration-matched confusion (in `a9_rescore.json`) |
| F6.5 | MEDIUM | CONFIRMED | `a17`, `a17b` | robustness to val recordings | no | seed × recording mixed model (CPU) |
| F4.2 | MEDIUM | CONFIRMED | patch and gen sets | comparisons of real-box arms vs simulator-box arms | via E1/E2 | disclose |
| F5.4 | MEDIUM | CONFIRMED | `rd_realism.py` usage | generator FID | no | FID against a disjoint real split |
| F1.6 | MEDIUM | CONFIRMED | `src/rd_step5.py:271` | patch sets near the Doppler edge (1.2%) | no | disclose |
| F9-a | MEDIUM | CONFIRMED | `scripts/rd_truth_train.py:159` | provenance | no | store a data hash per run |
| F9-b | MEDIUM | CONFIRMED | every synthetic set | seed SD = training noise only | ideally a 2nd draw of key sets | disclose |
| F7.1 | LOW | CONFIRMED | `rd_gen_real_scenes.py` (steps 100) vs `realism_n*.json` (steps 250) | generator snapshot choice | no | disclose |
| F8-a/b | LOW | CONFIRMED | `scripts/rd_train.py:56-63`; slant vs ground range | none material | no | disclose |
| F9-c | LOW | CONFIRMED | captions | eng_obj_cyc 2 seeds in caption | no | rebuild pack |

Verified correct (no finding):
- the metric (F3.1)
- FID and KID (F5.1)
- physics (Part 8)
- caches, checkpoints and staleness (Part 9, F7.1)
- background-swap isolation (F1.4)
- Figure-6 example scene identity (F1.5)
- the budget audit's 2-scalar leak

## B. Reproduced results

- All 26 val checkpoints: primary and all 234 per-class/radius APs, by independent decode + independent metric
  (max |Δ| 2e-16, GPU bf16 as the originals).
- 3-seed means: real 0.473, bg_patch_all 0.362, patch_all 0.326, shuffled 0.264, simobj 0.228,
  gen_real_scenes 0.222, coherent 0.165, tuned 0.120, blobs 0.099, spec 0.096, eng_objects 0.079, eng_obj_ped 0.064.
- FID/KID formulas; Spearman ρ for the 44 sets (−0.13 Inception, −0.36 radar), the 16 planned sets, and the DiT family (−0.96).
- Shortcut seed-1 counts: simobj 474 / 66, patch 300 / 214, coherent 314 / 48.
- LORO table (`docs/notes/loro.md`), reproduced from the audit's own detections.
- Budget audit: standardisation shift ≤ 0.024 SD; real-N subsets are nested and train-only.
- Generator checkpoint choice and conditioning lists.
- Renderer physics: geometry, R⁴, noise, RCS, Doppler sign.

## C. Not reproduced, contradicted, or not checkable

- **Contradicted:**
  - "pooled p" values (F6.1)
  - "test used once" (F4.1)
  - "identical positions, only the factor differs" (F1.1)
  - "15% of pedestrians called cyclist" as a property of the set: it is seed-specific (coherent 15.6 / 5.8 / 9.3%) (Part 2)
  - coherent as the shortcut control (Part 2)
  - "0.044 = smallest trustworthy difference" for 3-vs-3 contrasts (F6.2)
- **Not established as claimed:**
  - tuned < coherent (F6.3, F6.5)
  - signals > positions (F6.3)
  - matched > shuffled as an appearance effect (F1.3)
  - DiT FID predicts usefulness (F7.4)
  - d helps at N = 50 (not val-blind, 1 seed)
  - the budget audit's "val-informed snapshot can only help c" (F7.3)
- **Traced but not re-inferred:** the low-data fine-tunes (`ft_*`), the swaps, eng_* and the recipe arms. Their stored JSONs were read; their checkpoints were not re-run.
- **Not checkable:**
  - the manuscript text and Table VI (24 Dec draft not on disk)
  - the radSeq DiT sampler and parameterisation code (outside this repo)
  - micro-Doppler kinematics of each class
  - fig4 class footprints

## D. Reruns needed (no reruns were done in this audit)

| # | Run | Why | Seeds | ≈ GPU-h |
|---|---|---|---|---|
| 1 | E1: simobj maps + donor-convention boxes | isolate label geometry (F1.1) | 3 | 6.6 |
| 2 | E2: patch_all maps + simulator boxes | isolate appearance (F1.1) | 3 | 6.6 |
| 3 | real_scene_patch seeds 2–3 (already queued) | shortcut seed support (F2.4) | 2 | 4.4 |
| 4 | real_scene_patch with simulator boxes for the pasted classes | remove the label-geometry cue from the shortcut | 3 | 6.6 |
| 5 | real_bg_simobj seeds 2–3 | complete the 2×2 (F6.4) | 2 | 4.4 |
| 6 | ft arms a and c, seeds 2–3, at N = 25 and 100 | low-data curve (F7.3) | 8 runs | 2 |
| 7 | (optional) E3: shuffled with fixed supervision | position-match claim (F1.3) | 3 | 6.6 |
| 8 | (optional) uninformative-pretraining control for arm b | budget asymmetry (F7.3) | 3 | 7 |
| 9 | (optional) 3 DiT draws at fixed N (snapshots/steps) + truth tests | does FID rank at fixed N (F7.4) | 3 × 1 | 3 gen + 6.6 |

Required (1–6): ≈ 31 GPU-h. With options: ≈ 55 GPU-h. All are new runs: no existing job or script needs editing,
and E1/E2/#4 need only a labels rewrite of cached npz files plus a CPU repaste.

## E. Prioritised low-GPU correction plan

1. **CPU, now:** rewrite the statistics.
   - Welch CIs with Holm correction; Student t instead of z.
   - Drop the fixed 0.044 band for between-arm contrasts.
   - Seed × recording mixed model from `a9_rescore.json`.
   - Per-radius tables.
   - The 2×2 instead of the additive ladder.
2. **CPU, now:** correct the text.
   - Supervision is inherited in patch sets (F1.1).
   - Test-use history (F4.1).
   - Single-seed status of patch, bg_simobj and all fine-tunes.
   - The DiT FID correlation as N-driven (F7.4).
   - Generator object fidelity (F7.2).
   - Sampler step mismatch (F7.1).
   - Single dataset draws.
3. **CPU, now:** replace the shortcut confusion numbers with the one-to-one, calibration-matched version, and use simobj as the control (Part 2).
4. **GPU, ≈ 13 h:** E1 + E2. This decides whether "signals" is appearance or labels, and it is the only rerun that can rescue
   the headline gap-ladder claim.
5. **GPU, ≈ 11 h:** patch seeds 2–3 + the box-controlled patch. This decides the shortcut claim.
6. **GPU, ≈ 6 h:** bg_simobj seeds 2–3 + fine-tune seeds. These complete the 2×2 and the low-data curve.
7. **Optional:** E3, the uninformative-pretraining control, and the fixed-N FID test.

## F. Claim-by-claim assessment

The abstract and conclusion text are not available (the manuscript is not on disk). The claims below are the brief's quoted
conclusions and the headline sentences of `results/paper/captions.md`.

| Claim | Assessment | Action |
|---|---|---|
| Title / thesis: "Realism is not utility" | Holds for whole-map Inception FID across 44 sets (ρ −0.13 [−0.43, +0.21]) and for FID's blindness to object-level changes (F5.2). Radar-feature FID shows a weak realism–utility association (−0.36 [−0.61, −0.06]), driven by the DiT sets (−0.11 without generators). Object-level realism (real patches) does associate with utility, though confounded (F1.1). | **Weaken** to "whole-map realism scores do not predict detection utility" |
| fig1: "better-looking maps can train worse" (tuned FID 35 → 0.120 vs coherent FID 189 → 0.165) | The direction holds, but −0.045 [−0.093, +0.004] is not established (seed Welch p 0.058; recording CI spans 0) | **Weaken** or pick an established pair; show CIs |
| fig2: "realism scores do not predict training value" | See the title row; within the DiT family FID tracks utility only through N (F7.4) | **Weaken**; add CIs; add the common-cause caveat |
| fig3 gap ladder: positions +0.063, signals +0.098, background +0.036, rest +0.110 | Rest: established. Positions: suggestive (recording CI excludes 0; seed Holm p 0.13). Signals: confounded by labels (F1.1) and not established across seeds. Background: not established. The decomposition is order dependent (F6.4). | **Reframe** as a 2×2; rerun E1/E2 |
| "Real object signals improve utility" | Plausible for cyclists and cars, confounded with supervision | **Weaken** until E1/E2 |
| "Real signals must match their positions" | Shuffle changes the box statistics too (F1.3); not established | **Withdraw** or rerun E3 |
| "0.228 → 0.326 is due to object appearance" | Pedestrian part = localisation; rest = appearance + labels jointly | **Withdraw** as stated |
| fig5: "partial realism creates a classification shortcut" | Strongly suggested by seed 1 (detection intact, class assignment fails), but 1 seed, cue unidentified, wrong control | **Weaken** to "suggests"; rerun patch seeds + box control |
| fig6: generators at N = 25…250 draw the requested trajectory | 12–45% of objects missing, car peaks displaced > 4 cells in 16–58% (F7.2) | **Add** fidelity numbers |
| fig7: generator pretraining does not beat real-only; simulator pretraining helps at low N | Consistent sign at all 4 N, 1 seed each; budget asymmetry for b | **Keep with caveats**; add seeds |
| fig8: grey band ±0.044 = "matters" | Post hoc; assumes homoscedasticity (F6.2) | **Replace** with per-contrast CIs |
| fig9: scene recipe at N = 25 | Single-seed recipe arms vs a 3-seed b; not audited in depth | **Label exploratory** |
| "Val only, test used once" | True for the RD study; false for the project (F4.1). Val also selected the recipe, the fine-tune length and the generator snapshots (shared, disclosed) | **Correct** the statement |

## G. Answers to the seven questions

1. **Is the central finding valid?**
   - The negative half (whole-map realism scores do not predict detection utility) is valid in a weakened form:
     - Inception FID shows no association over 44 sets and is blind to object-level interventions.
     - Radar FID's weak association and the DiT family's strong one are explained by the amount of real data (F5.3, F7.4).
   - The positive half (what makes synthetic data useful: positions, then signals, then background) is not established.
     - The signal step changes supervision together with appearance (F1.1).
     - Most ladder contrasts are within seed noise (F6.3).
     - The decomposition is order dependent (F6.4).
2. **Are the comparisons controlled?**
   - Background swaps: yes.
   - Object-patch steps: no; the boxes change with the patches (F1.1).
   - Shuffled control: no; the box statistics change (F1.3).
   - Shortcut: the published control is coherent, but the controlled one is simobj (Part 2).
   - Generator and low-data arms: controlled in real-data budget, but not in optimisation budget or in val-blindness (F7.3).
3. **Are there implementation errors that change results?**
   - No error changes a stored truth score: the metric, inference, caches, checkpoints and physics are correct, and
     every stored score reproduces exactly.
   - Errors that change reported statistics or interpretation:
     - the z-based pooled p (F6.1)
     - the any-class, circular, fixed-threshold confusion count (F3.2)
     - the undocumented label overwrite (a design choice, F1.1)
4. **Which conclusions survive?**
   - Real data remains far ahead: bg_patch_all → real +0.110, established across seeds and recordings.
   - The engineered pedestrian change harms (−0.101).
   - Inception FID does not rank the 44 sets and is blind to object-level edits.
   - DiT pretraining did not beat real-only fine-tuning in this setup (consistent sign, 1 seed).
   - Every stored number is computed correctly.
5. **Which must be withdrawn or weakened?**
   - **Withdraw:**
     - "identical positions, only the factor differs"
     - "0.228 → 0.326 due to appearance"
     - "real signals must match their positions"
     - "signals matter more than positions"
     - the DiT FID–utility correlation as evidence for FID
     - the pooled p-values
     - the 0.044 rule for 3-vs-3 contrasts
     - "test used once"
   - **Weaken:**
     - the shortcut (to "suggests")
     - tuned-worse-than-coherent
     - "realism does not predict utility" (to whole-map scores, with CIs)
     - the additive ladder (to a 2×2)
     - the low-data curve (single seed)
6. **Can the existing results be trusted?**
   - The numbers: yes. They reproduce exactly, and there are no stale caches and no wrong checkpoints.
   - The interpretations: only where listed under 4.
   - Every single-seed result (step 6 patch, bg_simobj, swaps, fine-tunes, n-curves) is exploratory.
7. **What is the minimum additional work before submission?**
   - CPU: the statistics and text corrections (plan items 1–3).
   - GPU, ≈ 31 h:
     - E1 + E2 (3 seeds each)
     - real_scene_patch seeds 2–3 and a box-controlled patch
     - bg_simobj seeds 2–3
     - seeds 2–3 of fine-tune arms a and c at two N
   - Without E1/E2, the paper should not attribute the patch gain to appearance.

## H. Verification scripts

Run from the repo root with `/truenas/home/arigra/.venv/bin/python audit/scripts/<name>.py`; outputs in `audit/out/`.

| Script | Purpose |
|---|---|
| `a10_fid_corr.py` | AUDIT A10: FID/KID vs truth correlations, recomputed from results/rd_realism/<set>.json and the per-seed truth in |
| `a11_fid_formula.py` | AUDIT A11: FID/KID formula check. Independent FID via eigendecomposition (sqrt of S1^1/2 S2 S1^1/2) vs the repo's |
| `a12_leakage.py` | AUDIT A12: (1) exact duplicate frames between real train and val caches (hash of every frame); |
| `a13_physics.py` | AUDIT A13: analytic checks of the coherent renderer (src/coherent_sim.py, CPU) and conventions. |
| `a14_generator.py` | AUDIT A14: do DiT samples contain the requested objects? Signal-only (no detector). Each gen_real_scenes / gen_nN |
| `a14b_copy_baseline.py` | AUDIT A14b: baselines for A14's copy check (whole-map Pearson r of a generated frame vs its source real frame). |
| `a15_common_cause.py` | AUDIT A15 (Ari's common-cause hypothesis for the DiT-family FID-utility correlation). |
| `a15b_distance_to_real.py` | AUDIT A15b (POST HOC, exploratory; chosen after seeing A15): object-signal DISTANCE to real (class-mean \|peak-above-floor |
| `a16_staleness.py` | AUDIT A16: stale-cache / provenance checks. For every val JSON with synthetic_set_md5 (= the cache's code_md5 at |
| `a17_recording_bootstrap.py` | AUDIT A17: recording-level uncertainty on real val (6 recordings) from the audit's own detections. |
| `a17b_bootstrap_real.py` | AUDIT A17b (a17 for the one pair it skipped: the gate runs are named unet_lr0.001_e200_s*, no set prefix). A17: recording-level uncertainty on real va |
| `a18_shortcut_tables.py` | AUDIT A18: Part 2 tables from audit/out/a9_rescore.json (GPU-bf16 detections, independent metric). |
| `a1_box_compare.py` | AUDIT A1: compare cached TRAINING labels across the real-scene sets, object by object. |
| `a2_peak_vs_box.py` | AUDIT A2: where is the signal peak relative to the supervised box, per set and class, vs REAL train/val labels? |
| `a3_per_radius.py` | AUDIT A3: per-radius, per-class centre AP of the stored val JSONs (no recomputation; reads stored numbers). |
| `a4_infer.py` | AUDIT A4: inference (val only) of stored final checkpoints; INDEPENDENT decode. CPU fp32 by default; `AUDIT_DEVICE=cuda` → GPU bf16 as the originals (used for Part 3). |
| `a5_metric_unit.py` | AUDIT A5: analytic unit tests for the independent metric AND the original src/rd_metric.evaluate (black box). |
| `a6_example_00005.py` | AUDIT A6: sequence 00005 frame 04 in every real-scene set (train and val): objects, box centres, peaks; figure. |
| `a7_targets.py` | AUDIT A7: CenterNet training targets implied by the cached boxes (independent re-derivation of the |
| `a8_stats.py` | AUDIT A8: independent statistics from the stored per-seed val primaries (results/*/val/*.json). |
| `a9_rescore.py` | AUDIT A9: rescore audit detections (a4_infer.py, top-200; Part 3 used the GPU-bf16 set in out/dets_gpu) with the INDEPENDENT metric. |
| `audit_metric.py` | AUDIT: independent class-aware centre AP (no project imports). |

---

## Addendum (2026-12-26, after the PI's post-audit plan, step E)

- **F6.3 Holm correction [corrects this report]:** `a8_stats.py` applied Holm over the 12 *testable* contrasts while
  the text said 16. The new `audit/scripts/a8b_stats_holm16.py` counts all 16 (untestable = p 1).
  - On the original inputs, coherent → eng_obj_ped has Holm p = **0.058** (was 0.043): **suggestive, not established**.
  - bg_patch_all → real stays established (0.021).
  - With the current results (real_bg_simobj s3 arrived), bg_simobj → bg_patch_all is +0.184, Holm 0.011 (n 2/3).
  - Output: `audit/out/a8b_stats_holm16.json`.
- **F6.6 (new, MEDIUM, CONFIRMED): the pedestrian scatterer swap also changes supervision** (`a19_engped_boxes.py`; `docs/notes/eng_obj_ped_supervision.md`).
  - It adds 15.6% more pedestrian labels (weak objects, median 6 dB).
  - Only 13% of matched pedestrian boxes are identical.
  - Doppler extent narrows by about 30%.
  - Centre shifts are small (median 0.5 cell).
  - The −0.10 drop occurs at every radius, so it is not a localisation artefact. But it belongs to "point model + its
    labels", not to appearance alone.
- **The 0.044 rule is withdrawn** from figures (fig8 band, fig9 pass line), captions and notes (dated amendments).
  `scripts/rd_final_test.py` and the frozen `results/final_test/plan.json` still carry it. The final test is deferred,
  and its rule must be re-registered before it runs (see `docs/notes/second_detector_amendment.md`).
