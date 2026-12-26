# Journal batch: pre-registration (2026-12-24)

Written and committed before any run of this batch. Everything uses the frozen truth protocol (results/rd_gate/selected.json:
U-Net CenterNet, lr 1e-3, cosine, 5% warmup, batch 32, Doppler flip, final checkpoint; primary = class-mean centre AP
over radii 1/2/4 cells on **real CARRADA val**). Test is never loaded. Fine-tunes are scripts/rd_gencurve_ft.py's
(real-N, 5,000 steps); seed s of a fine-tune arm = pretrain seed s + fine-tune seed s (as rd_recipe_prereg.md).

Entry point: scripts/rd_journal.py (`list` prints the queue; `task ...` runs one item, calling the existing, unchanged
training code). Jobs: ~/jobs/rd_journal.sh (new copy), ~/jobs/submit_journal.sh (2 lanes, `afterany` chains).

Decision rule everywhere: a difference "matters" if 3-seed means differ by ≥ 0.044 (the gate's seed-noise yardstick,
0.042, rounded up as in rd_recipe_prereg.md). No set, recipe or metric is changed after seeing results.

## Queue order (most important first): d, a, b, c. Part e is not queued.

| Part | Runs | GPU-h (A6000) |
|---|---|---|
| d gap ladder, 2 new sets × seeds 1–3 (+ builds) | 6 | ~14 |
| a truth seeds to 3 | 27 | ~59 |
| b low-data curve seeds to 3 | 28 tasks (16 pretrains + 28 fine-tunes) | ~44 |
| c recipe stage 2 | 4 (pretrain + fine-tune) | ~10 |
| **queued total** | 65 jobs | **~128 (~64 h wall on 2 lanes)** |
| e RADIal replication (proposal only) | | ~80 + 1–2 days of code |

## (a) Truth-test seeds to 3 (CARRADA)

New seeds: blobs s2–3, spec s2–3, real (gate recipe) s3, gen_real_scenes s3, eng_objects s3, eng_obj_ped/cyc/car s2–3,
real_bg_simobj s2–3, and all six swaps s2–3 (every swap's seed-1 score is within 0.06 of the coherent 3-seed mean 0.165:
scenes 0.172, strength 0.177, background 0.177, snr 0.167, windows 0.163, labels 0.147). tuned and coherent already
have 3 seeds. All sets' code md5 was checked on 2026-12-24: no set is rebuilt.

Reported: 3-seed mean, per-seed values, per-class AP. Expected: seed-1 rankings hold; the swaps stay within 0.044 of
coherent (no single swap matters), labels being the most likely exception.

## (b) Low-data curve to 3 seeds

Arms a (real-N only), b (coherent init), c (gen_nN init) at N = 25, 50, 100, 250; d (gen_simscenes_nN) at N = 50, 100;
e (transplant_nN) at N = 25, 100 (the N values where those sets exist). Seeds 2–3 everywhere (b at N=25 already has 3).
c, d, e pretrain their seed-s synthetic detector first (200 epochs), then fine-tune with seed s.

Reported: per arm and N, 3-seed mean and range. Pass rule per N: an arm beats a if its mean is ≥ 0.044 higher.

## (c) Recipe stage 2

As rd_recipe_prereg.md: R1 and R2 seeds 2–3, pretrain + real-25 fine-tune, run names
ft_R{1,2}_n25_unet_lr0.001_e20_s{2,3}. Pass rule as in that file: 3-seed mean ≥ b's 3-seed mean (0.2106) + 0.044.

## (d) Gap ladder: two new sets (src/rd_gapladder.py)

- **real_bg_patch_all**: step 7's real_scene_patch_all objects (same simulated scenes, seeds, labels and matched real
  train patches for all three classes) pasted on step 8's real empty 12-frame train backgrounds (same BG_SEED + seed
  draw as real_bg_simobj). Every map value is real CARRADA input; no standardisation.
- **real_patch_shuffled**: real_scene_patch_all with each class's patches permuted across all objects of the split
  (fixed generator, seeds 4e9 / 4e9+1); same backgrounds and positions, boxes follow the pasted patch.

3 seeds each. Smoke-tested on 2 val sequences (2026-12-24): real_bg_patch_all mean 0.255 / sd 0.045 (real input:
0.257 / 0.045); objects and pastes as step 7.

**Expected results (written before any run):**
- real_bg_patch_all: 3-seed mean within 0.044 of real_scene_patch_all's (0.326) or above it, and still below real
  (gate runs 0.456 / 0.475) by more than 0.044. Reading: near 0.33 → the residual gap to real is in the scenes/labels
  (layout, counts, motion), not the background; ≥ 0.42 → the simulated background was the remaining shortfall.
- real_patch_shuffled: if a patch's appearance must agree with where it sits (range/Doppler-dependent signature), the
  3-seed mean drops ≥ 0.044 below real_scene_patch_all's, mostly in car AP; within 0.044 → the detector learns
  appearance independent of position.

## (e) RADIal RD replication: not feasible as defined; proposal, not queued

The CARRADA gate cannot be passed on RADIal as defined:
1. No RD yardstick: FFT-RadNet outputs range–azimuth detections, no Doppler.
2. Labels are centres only (no extent), so box AP and box-sized heatmaps are undefined.
3. DDMA: each target appears at several Doppler copies; only the Tx0 copy is labelled.
4. 17% of consecutive labelled samples are not consecutive frames, so 5-frame stacks need the raw sequences.
5. realness has no RADIal RD loader, real-N subsets or coherent RADIal RD sets.

**Closest valid version (for Ari to decide):** a single-class centre-AP RD detector (same CenterNet, radii scaled to
RADIal cells); all DDMA copies labelled (or folded into one detection before scoring); stacks from raw frames; gate =
our range-only centre AP ≥ 0.90 × FFT-RadNet's range-only AP on val. Then truth test for coherent (a RADIal coherent set
from specs) and real, and curve arms a and b at N = 25, 100 (250 if time), 3 seeds. RD grid ~8× CARRADA's, so a truth
run is ~8–16 GPU-h; ~80 GPU-h total after ~1–2 days of code.

## Amendment 2026-12-26: part e dropped

Part (e), the RADIal RD replication, is **dropped** (Ari, 2026-12-26). No RADIal or RADDet replication now: the paper's
claims are restricted to CARRADA, with the Oct–Nov three-dataset phase (protocols F and O, EXPERIMENT_INDEX.md
sections B–C) cited as supporting evidence only. Parts a–d and the recipe stage are unchanged.
