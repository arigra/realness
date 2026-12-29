# Second detector, reduced plan: pre-registration (2026-12-29)

Replaces part C of `journal_batch2_prereg.md` (postponed in `second_detector_amendment.md`). Written and committed
before any ResNet-18 run exists (`results/rd_det2/` is absent). Conditions are chosen from U-Net scores and FID only.
Real CARRADA **val** only; the test split is not used.

**Question.** Which findings hold for a detector with a different backbone?

## Detector and recipe (unchanged from part C)

CenterNet with a ResNet-18 encoder and a top-down decoder to stride 2 (`src/rd_detector.py`). Same 5-frame input,
heads, loss, decoding, Doppler flip, metric and splits as the U-Net.
1. Grid on real train, seed 0: lr {3e-4, 1e-3} x epochs {100, 200}; highest val primary wins (ties: lower lr, fewer
   epochs). This uses real val to choose the detector recipe, as was done for the U-Net. It is disclosed as such, and no
   simulator or generator is chosen on it.
2. Gate: seeds 1 and 2 of the chosen recipe reach 0.4016 (`results/rd_gate/gate.json`); if they split, 2 of 3 with
   seed 3. If the gate fails, no synthetic run is made and the paper keeps the one-detector limitation.

## Conditions, 5 seeds each (seeds 1-5)

> **Amendment 2026-12-29, 20:30, before any ResNet-18 score exists.** A 400-step speed test measured 0.023 s per step
> (U-Net: 0.15), so a 50,000-step run takes about 0.5 h. The whole plan then costs about 22 GPU-hours, below the 35 h
> limit. Decided on speed alone: (1) seeds 1-5 instead of 1-3, because three seeds left several U-Net contrasts
> unresolved; (2) tier 2 runs; (3) "generator then real" at N = 25 is added as contrast G5. The gate still uses seeds 1-3.

| tier | condition | U-Net mean (3 seeds) | Inception FID | why |
|---|---|---|---|---|
| 1 | real | 0.473 | 3.9 (real vs real) | reference |
| 1 | coherent | 0.165 | 189.0 | main simulator |
| 1 | tuned | 0.120 | 35.3 | looks closer to real, trains worse |
| 1 | eng_obj_ped | 0.064 | 188.9 | same FID as coherent, lowest U-Net score |
| 1 | real_scene_simobj | 0.228 | 188.1 | same FID as coherent, highest U-Net score |
| 1 | real only, N = 25, clip choices 0-2 | 0.155 / 0.208 / 0.174 | - | low-data baseline |
| 1 | coherent then real, N = 25, clip choices 0-2 | 0.211 / 0.299 / 0.266 | - | low-data gain |
| 1 | generator (gen_n25) then real, N = 25, clip choice 0 | 0.110 | - | does the generator also hurt here? |
| 2 | real only, N = 25, 55,000 steps, clip choice 0 | 0.140 | - | is the gain only longer training? |

Rule for the FID pair: among the coherent-renderer sets with Inception FID 188.0-189.5 and three U-Net seeds, the
lowest and the highest mean score. Tier 2 runs only if the measured training speed keeps the whole plan at or below
35 GPU-hours. That decision is made on speed, before any score of a synthetic or low-data condition is read.

Fine-tuning: 5,000 steps, the chosen lr, starting from random weights (real only) or from the ResNet-18 detector
trained on coherent (or on gen_n25) with the same seed. The gen_n25 generator snapshot was chosen by realism on part of
real val (`budget_audit.md`), so G5 is not free of validation data.

## Contrasts (one family, Holm over 5)

| member | contrast | U-Net difference |
|---|---|---|
| G1 | coherent - tuned | +0.045 |
| G2 | coherent - eng_obj_ped | +0.101 |
| G3 | real_scene_simobj - coherent | +0.063 |
| G4 | N = 25: simulator first - real only, averaged over the 3 clip choices within each seed | +0.079 |
| G5 | N = 25, clip choice 0: generator first - real only | -0.045 |

Welch 95% interval over seeds. Wording: **generalizes** = same sign as the U-Net and Holm p < 0.05; **same direction,
not resolved** = same sign, Holm p >= 0.05; **does not generalize** = opposite sign, or an interval that excludes the
U-Net difference. All three outcomes are reported. G4 is also given per clip choice. Secondary, not tested: per-class
AP, tier 2, the rank order of the 5 sources, and the recording-level bootstrap and leave-one-recording-out.

Seed spread is training noise only: each synthetic set is one draw.
