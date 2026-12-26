# Supervision ablation (appearance × supervision): pre-registration (2026-12-26)

Written and committed BEFORE any set of this study is built and before any run. Motivation: the audit
(`audit/REPORT.md`, F1.1–F1.3, F2.4, F6.2–F6.4) found that every real-patch set inherits the donor's real
annotation box together with its real signal, so the gap-ladder "signals" step and the step-6 "shortcut" confound
appearance with supervision. Protocol T unchanged (`results/rd_gate/selected.json`; U-Net CenterNet, lr 1e-3, 200
epochs = 50,000 steps, final checkpoint; truth = real CARRADA **val**). The test split is not used.

## Sets (built from cached datasets only; no simulation, no regeneration)

Builder `src/rd_ablation.py` (new). Each set copies the RD maps of one cached set **bit for bit** and the boxes of
another, object by object (same keys, sample order, object counts, classes and scene ids; verified before use).
Train and synthetic-val splits are both built this way; truth is real val, as always.

| Set | RD maps from (bit-for-bit) | Boxes from | Role |
|---|---|---|---|
| `abl_E1` | real_scene_simobj | real_scene_patch_all (donor real boxes) | simulator appearance, real-convention supervision |
| `abl_E2` | real_scene_patch_all | real_scene_simobj (simulator spread boxes) | real appearance, simulator supervision |
| `abl_patch_simboxes` | real_scene_patch (step 6) | real_scene_simobj, all classes | step-6 maps without the real-box cue |

Existing sets used: real_scene_simobj ("simobj"), real_scene_patch_all ("patch_all"), real_scene_patch ("patch"),
real_bg_simobj ("bg_simobj"), real_bg_patch_all ("bg_patch_all").

Before training, a data check (not a hypothesis test) quantifies target-to-signal alignment for simobj, patch,
patch_all, E1, E2, patch_simboxes and real train: (i) distance from box centre to the in-box signal peak; (ii)
fraction of the object's above-floor linear energy inside the box (window: box centre ± 12 range, ± 8 Doppler
cells; floor = median linear power of the window outside the box); (iii) share of boxes whose peak lies outside the
box (maximum of the box grown by 3 cells falls outside the box). A condition × class is flagged **systematically
misaligned** if its median (i) exceeds real train's by > 1 cell, or its (iii) exceeds real train's by > 5
percentage points. A flag is reported and kept; it does not stop the runs (misalignment is part of what E1/E2 vary).

## Hypothesis families

Effects are differences of seed means of the outcome (B − A). Holm correction is applied **within each family,
counting every member**; a member that cannot be tested (fewer than 2 seeds in an arm) enters Holm with p = 1.

**F1 — appearance × supervision (2×2: maps {sim, real patches} × boxes {sim, real}).** Outcome: primary.
| Member | Contrast |
|---|---|
| F1.1 appearance given simulator boxes | E2 − simobj |
| F1.2 appearance given real boxes | patch_all − E1 |
| F1.3 supervision given simulator appearance | E1 − simobj |
| F1.4 supervision given real appearance | patch_all − E2 |
| F1.5 interaction | (patch_all − E1) − (E2 − simobj) |

**F2 — shortcut.** Primary outcome: **pedestrian → cyclist confusion** = share of all real-val pedestrian objects
(835) whose one-to-one match is a cyclist detection, at the equal detection budget K = 2,000 (definition below).
Secondary outcomes: primary, per-class AP.
| Member | Contrast |
|---|---|
| F2.1 partial realism with real boxes | patch − simobj |
| F2.2 partial realism without the real-box cue | patch_simboxes − simobj |
| F2.3 contribution of the real boxes | patch − patch_simboxes |
| F2.4 completing realism (all classes real, real boxes) | patch_all − patch_simboxes |

**F3 — background × objects (2×2: background {sim, real} × objects {sim, real patches}).** Outcome: primary.
| Member | Contrast |
|---|---|
| F3.1 background given simulated objects | bg_simobj − simobj |
| F3.2 background given real patches | bg_patch_all − patch_all |
| F3.3 objects given simulated background | patch_all − simobj |
| F3.4 objects given real background | bg_patch_all − bg_simobj |
| F3.5 interaction | (bg_patch_all − bg_simobj) − (patch_all − simobj) |
"Objects" in F3 means real patches **with their donor boxes**; F1 separates the two parts.

## Hypotheses and expected results (written before E1/E2/patch_simboxes exist)

- **H1 (supervision matters):** F1.3 > 0 and F1.4 > 0. Expected from the audit's per-radius gains (F1.2 of the
  audit: the pedestrian gain simobj → patch_all is +0.105 at radius 1, +0.013 at radius 4): the supervision effect is
  concentrated at radii 1–2, and the localisation offset vs real val boxes moves toward 0 with real boxes.
- **H2 (appearance matters):** F1.1 > 0 and F1.2 > 0, concentrated in cyclists and cars and at radius 4 (audit
  per-radius gain +0.150 / +0.157 at radius 4).
- **H3 (interaction):** F1.5 ≠ 0 is not predicted in sign; if real appearance only pays off with boxes that fit
  it, F1.5 > 0.
- **H4 (shortcut):** if pedestrians are called cyclist because of signal appearance, F2.2 > 0 and F2.3 ≈ 0; if the
  real-box geometry is the cue, F2.2 ≈ 0 and F2.3 > 0. Seed-1 value for patch: 486 / 835 = 58% at K = 2,000 vs
  simobj 122 / 835 = 15% and patch_all 34 / 835 = 4%. F2.4 < 0 is expected (completing realism removes the
  confusion).
- **H5 (background):** no prediction of sign for F3.1/F3.2; the audit found F3.5 ≈ +0.09 with bg_simobj at n = 1.

Decision wording: a member is **established** if its Holm-adjusted Welch p < 0.05; **suggestive** if the unadjusted
95% Welch CI excludes 0 but Holm does not hold; otherwise **not established**. There is no fixed threshold (the
0.042/0.044 rules are not used). With 3 vs 3 seeds an exact permutation test cannot go below p = 0.10; the Welch test
is therefore the pre-registered test, and its normality assumption is stated as a limitation.

## Analysis

1. Effect sizes with Welch 95% CIs (Welch–Satterthwaite df; for the interactions, SE = √Σ s²ᵢ/nᵢ over the four
   arms with the corresponding df).
2. Holm within each family as above.
3. **Recording-cluster bootstrap** (2,000 resamples of the 6 val recordings, fixed models; `audit/scripts/
   a17_recording_bootstrap.py` method) and leave-one-recording-out, reported **separately** from the seed CIs.
4. Per class, per radius (1, 2, 4) and **class-agnostic** centre AP for every arm and member.
5. **Localisation error:** signed centre offset (range, Doppler) of same-class one-to-one matches at radius 4
   (top-50 per frame) relative to the real val box centres, per class.
6. **Confusion at equal detection budgets:** each model's detections are its top-50 per frame; the budget-K
   threshold is the K-th highest score pooled over all val frames, K ∈ {1,000, 2,000 (primary), 4,000}; greedy
   one-to-one class-agnostic matching by descending score, Euclidean radius 4 cells, to the nearest unmatched GT;
   rows = GT class, columns = called pedestrian / cyclist / car / missed (`audit/scripts/a9_rescore.py`,
   `confusion_1to1`).
7. Per recording and per seed tables for every arm.
8. **Seed SD is detector-training noise only**: each set is one dataset draw (one simulator draw, one paste), so
   the CIs do not include dataset-draw variance and understate the uncertainty of "set A vs set B".

Inference for these analyses runs on the session GPU (inference only) with `audit/scripts/a4_infer.py`'s
independent decoder, and the stored primaries must be reproduced before any new number is reported.

## Runs (3 seeds each, ≈ 2.2 GPU-h per run)

abl_E1 s1–3, abl_E2 s1–3, real_scene_patch s2–3 (batch 2 B), abl_patch_simboxes s1–3, real_bg_simobj s2–3 (s3
exists; s2 is a held job). Training wrapper `scripts/rd_ablation_train.py` (new): `scripts/rd_truth_train.py`'s
main() unchanged, outputs in `data/rd_ablation/` and `results/rd_ablation/`.

## Outside these families

The low-data arms (a, b, c × N 25/50/100/250 × seeds 1–3), the real-subset resampling and the compute-matched
55k-step control are analysed as in `journal_batch2_prereg.md`, but with Welch CIs instead of the 0.044 rule.
