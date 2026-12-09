# RD study step 4c: engine sub-swaps on CARRADA (pre-registration)

Written 2026-12-05 on Ari's instructions, before any engine set was built or any run started. Same protocol as the
one-way swaps (`docs/notes/rd_swap_prereg.md`).

## Why
- All 6 reverse swaps tie with the old tuned simulator, and no one-way swap clears the bar.
- What the 12 component swaps left untouched is the **rendering engine**.
- This step swaps three engine pieces, one at a time, from the old engine (`src/carrada_sim.py`, which the old tuned simulator renders with) into the new (coherent) simulator.

## Rule (fixed now; as step 4)
- **Score:** the real CARRADA val primary (class-mean centre AP over radii 1/2/4) of the final checkpoint.
- **A piece matters** if |score − **0.1650**| > **0.042**.
  - 0.1650 is the coherent mean (seeds 1–3: 0.1785 / 0.1413 / 0.1753).
  - 0.042 is 2 × the coherent seed SD of 0.021.
  - The difference to coherent seed 1 (0.1785, the same training seed) is reported too.
  - A piece under the threshold is reported as "not resolved at 1 seed", not as "no effect".
- **Test:** never evaluated.

## The three engine pieces (`src/rd_engine.py`)
| set | old engine's version swapped in | coherent version replaced |
|---|---|---|
| `eng_temporal` | Every scatterer (static and objects) gets a new random phase every frame. Pedestrian and cyclist total RCS is re-drawn every frame, from coherent's own per-object distributions (N(−4, 4) / N(2, 4) dBsm). Cars keep their per-object draw, as the old engine's cars keep 10 dBsm. | One fixed phase per scatterer, plus the −4πR/λ path term (coherent over frames). One RCS draw per object. |
| `eng_noise` | Noise added to the summed power after the FFT: per cell, the sum over the 8 virtual channels of \|complex Gaussian\|², white. | Complex ADC noise added per channel before \|·\|², which passes through the windows and the FFT. |
| `eng_objects` | The old point models (`carrada_sim._car_outline`, `_returns`): <br>• car: the 2-D footprint outline, self-shadowing, RCS renormalised at every aspect, scintillation N(0, 3) dB<br>• pedestrian: the 5-point walker (torso + 4 limbs, micro-range ±0.4 m)<br>• cyclist: rider + 3 frame points + 2 × 8 rim points | Coherent's 3-D models:<br>• car: faces, wheels and body points, peak-aspect RCS, self-shadowing, scintillation N(0, 2.5) dB<br>• pedestrian: the 9-point walker<br>• cyclist: 6 frame/rider points + 2 × 12 rim points |

### What each piece keeps from coherent
- **`eng_noise`:** the noise power is coherent's, 1.01 per channel and cell: thermal 1 plus ADC 20 dB below. The CARRADA spec has no receiver response or range gain, so this is flat.
  - The expected noise power, the noise floor and its distribution per cell are unchanged. Median map level: 8.95 vs 8.95 dB on 12 sequences.
  - What changes:
    1. noise no longer interferes with the signal in each channel
    2. neighbouring cells are no longer correlated through the windows. Doppler lag-1 correlation in far rows drops from 0.39 to 0.01.
- **`eng_objects`:** placement, motion and the per-object total RCS stay coherent's.
  - The old models are driven by the coherent object's start, velocity, heading and gait phase.
  - **RCS:**
    - Person and rider: the old per-frame U(−10, 5) draw is cancelled, so the body total equals the coherent object's total. Wheels keep their old offset to the old mean person total (−2.5 dBsm).
    - Car: the old nominal 10 dBsm is replaced by the coherent object's total.
  - **Geometry:** scatterers sit at the radar height (1 m). This is the old engine's 2-D geometry: 3-D range = 2-D range, elevation 0. Velocity is radial, equal to the old line-of-sight velocity.
  - **Phase:** each scatterer keeps one fixed random phase, as coherent's do. Re-drawing the phase every frame is `eng_temporal`'s piece.

## Unchanged from step 2 / step 4
- **Sets:** 1,002 + 100 sequences of 12 frames, giving 8,016 training samples. Seeds are coherent's (30,000,000 + i; val 31,000,000 + i).
- **Format and normalisation:** the same box rule and file format. Each set is standardised by its own training mean/std, then mapped to the real input's.
- **Recipe:** from `results/rd_gate/selected.json`.
  - `scripts/rd_engine_train.py` runs `scripts/rd_truth_train.py`'s loop unchanged.
  - Outputs go to `data/rd_swap/runs/` and `results/rd_swap/` (run names `eng_*`), next to the other swaps.
- **Runs:** 1 training seed (seed 1) per piece, 3 runs on shared_a6000, chained (afterany), one GPU at a time.

## Isolation (`scripts/rd_engine_check.py --n 20` → `results/rd_swap/checks_engine.json`)
- **Shared generator:** each sequence draws its static scene and objects from it exactly as coherent does. The swapped piece draws from a second generator (seed 10⁹ + the sequence seed).
- **Reproduction:** with no piece swapped, the code reproduces the step-2 coherent set on the first 20 training sequences:
  - boxes are identical
  - maps match within 1.3e-5 dB
- **Sequences (of 20) where a part differs from coherent:**

| set | render noise | static geometry | static phases | static level | object geometry | object phases | object level | map | boxes |
|---|---|---|---|---|---|---|---|---|---|
| eng_temporal | 0 | 0 | 20 | 0 | 0 | 15 | 10 | 20 | 10 |
| eng_noise | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 |
| eng_objects | 0 | 0 | 0 | 0 | 15 | 15 | 15 | 20 | 15 |

- **Below 20:**
  - 15 of the 20 sequences have objects.
  - `eng_temporal`'s object level and boxes differ only where a pedestrian or cyclist is present (10). Car-only sequences keep their RCS.
- **Scatterer count:** `eng_objects` has 20.8 object scatterers per frame against coherent's 28.9.

## Caveats (stated before any run)
1. **`eng_temporal` moves labels.** The label rule (existence: any return ≥ 0 dB; box from the noise-floor rule) sees the per-frame RCS, so boxes change with it. That is what the old engine did too. On 12 sequences, 158 labels against coherent's 168.
2. **`eng_temporal` RCS distributions are coherent's, not the old U(−10, 5).** Only the re-draw *rate* is the old engine's. The distribution is the strength component, already covered by `rev_strength`.
3. **`eng_noise` is not the whole old noise path.** The old engine also had no −4πR/λ term and no 3-D geometry; those belong to the other pieces. Its noise was also drawn from a separate CUDA generator. Here the noise is drawn on CPU from the second generator, with the same distribution.
4. **`eng_objects`:**
   - The old car outline is also shorter in Doppler: no wheel micro-Doppler, and one velocity for all points.
   - The rider's limbs swing along the heading only.
   - Wheels have a fixed old RCS offset.
   - Old scatterers have no height, so the elevation beam loss is 0 for them. Coherent's object scatterers sit at 0.05–1.7 m, a loss of at most about 0.1 dB at ≥ 5 m.
5. **One seed:** each piece is one training seed. Two pieces whose scores differ by less than about 0.03 (√2 × 0.021) are not resolved against each other.

## Reported for every run
From the final checkpoint, on real val only:
- the primary score
- per-class primary for pedestrian, cyclist and car (centre AP over radii 1/2/4)
- the class-agnostic centre AP at radius 4: classes merged in detections and labels

The first two are in `results/rd_swap/val/eng_*.json`. The third is computed from `final.pt` by `scripts/rd_swap_report.py`.

Only the primary score decides "matters".

## Prediction (Ari, 2026-12-05, before any run)
**`eng_temporal` drops the most:** its real-val primary is the lowest of the three.
- Reported alongside: whether its drop from 0.1650 exceeds 0.042, and whether its gap to the next-lowest piece exceeds 0.03 (caveat 5).

## Step 4c results (real val, seed 1; jobs 24135–24137)
| set | primary | Δ vs coherent mean | ped | cyc | car | agn@4 | matters |
|---|---|---|---|---|---|---|---|
| coherent mean [range, seeds 1–3] | 0.1650 [0.141–0.179] | | .368 [.297–.408] | .068 [.058–.077] | .059 [.050–.070] | .432 [.415–.453] | |
| eng_temporal | 0.1935 | +0.029 | .381 | .153 | .047 | .475 | no |
| eng_noise | 0.1669 | +0.002 | .317 | .145 | .038 | .383 | no |
| eng_objects | 0.0771 | **−0.088** | **.116** | .075 | .040 | .275 | **yes** |

- **The prediction "eng_temporal drops the most" is not confirmed.** eng_temporal scores the *highest* of the three.
- **eng_objects matters** (|−0.088| > 0.042). Its drop is mostly pedestrian (.368 → .116).
- **eng_temporal and eng_noise** each roughly double the cyclist score (.068 → .15), within one seed.

# Step 4d: engine follow-ups (added 2026-12-07, before any step-4d build or run; Ari's instruction)

## Runs (one GPU at a time, chained in this order)
1. **Class split of `eng_objects`** (`src/rd_engine2.py`):
   - `eng_obj_ped`: the old pedestrian model only
   - `eng_obj_cyc`: the old cyclist model only
   - `eng_obj_car`: the old car model only
   - The other classes keep coherent's models.
   - Every old object is still set up and stepped as in `eng_objects`, with the same second-generator draws. So the swapped class's scatterers are exactly `eng_objects`', and everything else is exactly coherent's.
2. **Seed 2** of `eng_objects`, `eng_temporal` and `eng_noise`, on the step-4c sets unchanged. `src/rd_engine.py` is not edited, so the sets are not rebuilt.
3. **`eng_temporal_noise`:** coherent + old temporal + old noise.
   - The temporal draws are `eng_temporal`'s (its second generator).
   - The noise realisations are `eng_noise`'s (a separate generator with the same seed).
   - So clouds and boxes equal `eng_temporal`'s, and only the noise is added.

Seed 1 for the new sets, giving 7 runs in total.

## Rule (unchanged)
- **Score:** real-val primary of the final checkpoint.
- **Matters:** |score − 0.1650| > 0.042.
- **Reported for every run:** primary, per-class primary and agnostic centre AP@4.
- **Seed-2 runs:** also reported are the 2-seed mean per piece, and the difference to coherent seed 2 (0.1413, the same training seed and the lowest coherent seed).
- **Test:** never evaluated.

## Predictions (Ari, 2026-12-07, before any run)
1. **`eng_obj_ped` alone gives most of the `eng_objects` drop** (pedestrian AP < 0.20).
   - Scored as confirmed if both hold:
     - `eng_obj_ped` pedestrian primary < 0.20
     - its primary drop from 0.1650 is more than half of `eng_objects`' drop, i.e. > 0.044
   - The "> half" criterion is my operationalisation of "most", fixed now.
2. **`eng_temporal` seed 2:** cyclist primary > 0.11 again.
3. **`eng_temporal_noise`:** primary > 0.165 + 0.042 = 0.207.

## Checks (`scripts/rd_engine2_check.py --n 20` → `results/rd_swap/checks_engine2.json`)
Maps are compared up to GPU float order (< 1e-3 dB).

- **Class swaps:** in every frame of the first 20 training seeds:
  - the swapped class's scatterers equal `eng_objects`'
  - every other scatterer, static or object, equals coherent's
  - the render-noise generator state equals coherent's

  | set | sequences with the class | map differs | boxes differ |
  |---|---|---|---|
  | eng_obj_ped | 5 | 5 | 4 |
  | eng_obj_cyc | 7 | 7 | 7 |
  | eng_obj_car | 8 | 8 | 8 |

- **`eng_temporal_noise`:**
  - Temporal piece only: reproduces `eng_temporal` (maps and boxes).
  - Noise piece only: reproduces `eng_noise`.
  - Both pieces: clouds and boxes equal `eng_temporal`'s, and the noise is the power-domain kind.

## Caveats
1. **Combination is not additive.** `eng_temporal_noise` tests whether the two cyclist gains, and eng_temporal's +0.029, add up. Each was one seed and under the threshold.
2. **The class swaps keep coherent's per-object total RCS.** As in `eng_objects`, only the point model changes.
3. **One seed for the new sets.** Seed 2 is for the three step-4c pieces only.

## Where the step-4d runs train (added 2026-12-07 12:45, Ari's instruction, before any step-4d result)
- **On the VS Code session's GPU (RTX A5000), sequentially, `nohup`:**
  - `eng_objects` seed 2 (started 12:38)
  - then `eng_temporal` seed 2, only if it can finish by 18:45; otherwise it moves to the batch chain
- **The scripts, paths and lock files are the batch jobs'.** The only difference is no W&B logging. Logs: `results/rd_swap/session_*.log`.
- **Batch chain on shared_a6000 (RTX A6000), one GPU at a time:**
  1. eng_obj_ped
  2. eng_obj_cyc
  3. eng_obj_car
  4. eng_temporal_noise
  5. eng_noise seed 2
- **The GPU of every run is recorded with its results.** A5000 and A6000 differ in float summation order and in speed, not in recipe.

## Step 4d results (real val; recorded 2026-12-09)
The rule is the same as above: a run matters if |primary − 0.1650| > 0.042. Per class is the primary (centre AP over radii 1/2/4); agn@4 is computed by `scripts/rd_swap_report.py`, in `results/rd_swap/report.json`.

| run | GPU | primary | Δ vs coherent mean | ped | cyc | car | agn@4 | matters |
|---|---|---|---|---|---|---|---|---|
| eng_obj_ped s1 | A6000, job 24464 | 0.0727 | **−0.092** | **.100** | .078 | .040 | .260 | **yes** |
| eng_obj_cyc s1 | A6000, job 24465 | 0.1575 | −0.008 | .366 | .059 | .048 | .434 | no |
| eng_obj_car s1 | A6000, job 24466 | 0.1443 | −0.021 | .295 | .082 | .055 | .397 | no |
| eng_temporal_noise s1 | A6000, job 24467 | 0.1452 | −0.020 | .311 | .100 | .024 | .378 | no |
| eng_noise s2 | A6000, job 24468 | 0.1505 | −0.015 | .267 | .093 | .091 | .425 | no |
| eng_objects s2 | A5000, session | 0.1006 | **−0.064** | **.122** | .075 | .105 | .352 | **yes** |
| eng_temporal s2 | A5000, session | 0.1834 | +0.018 | .360 | .130 | .061 | .500 | no |

**Seed-2 pieces:** 2-seed mean, and seed 2 minus coherent seed 2 (0.1413).

| piece | s1 | s2 | mean | s2 − coherent s2 |
|---|---|---|---|---|
| eng_objects | 0.0771 | 0.1006 | 0.0889 | −0.041 |
| eng_temporal | 0.1935 | 0.1834 | 0.1885 | +0.042 |
| eng_noise | 0.1669 | 0.1505 | 0.1587 | +0.009 |

### Ari's predictions, scored
1. **Confirmed.** eng_obj_ped pedestrian = 0.100 < 0.20, and its drop of 0.092 is more than half of eng_objects' 0.088. The old pedestrian model alone accounts for the eng_objects drop; the old cyclist and car models do not matter.
2. **Confirmed.** eng_temporal s2 cyclist = 0.130 > 0.11. The cyclist gain repeats (s1 .153, s2 .130, vs coherent .058–.077). For eng_noise it is weaker on s2 (.093).
3. **Not confirmed.** eng_temporal_noise = 0.145, short of the 0.207 threshold and below eng_temporal alone (0.194). The gains do not add; cyclist is .100.

### Notes
- eng_objects matters on both seeds, but less on s2: its drop vs coherent s2 is −0.041.
- Car AP is very seed-sensitive. eng_objects goes .040 → .105 and eng_noise .038 → .091 between seeds, against a coherent range of .050–.070. Single-seed car differences are therefore not interpretable.
