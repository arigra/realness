# RD study step 4: one-way swaps on CARRADA (pre-registration)

Written 2026-12-04 on Ari's instructions, before any step-4 set was built or any run started. Steps 1–2:
`docs/notes/rd_gate_prereg.md`, `docs/notes/rd_truth_prereg.md`.

## Question
Which single component of the old tuned simulator, swapped into the new (coherent) simulator with everything else
unchanged, moves the real-val score of the step-2 detector?

## Rule (fixed now)
- **Score:** real CARRADA val primary (class-mean centre AP over radii 1/2/4) of the final checkpoint.
- **A swap matters** if it moves the score by more than **2 × the coherent seed spread = 2 × 0.021 = 0.042**.
  - The spread is the SD of coherent seeds 1–3 (0.1785 / 0.1413 / 0.1753).
  - The reference is the **coherent mean, 0.1650**: a swap matters if |swap − 0.1650| > 0.042. The difference to coherent seed 1 (0.1785, the same training seed) is reported too.
  - Swaps under the threshold are reported as "not resolved at 1 seed", not as "no effect".
- **Test:** never evaluated.

## The six swaps (`src/rd_swaps.py`)
Each set is coherent with one component replaced by the old tuned simulator's version, as `src/tuned.py` /
`src/carrada_sim.py` implement it and `results/tuning/carrada.json` parameterises it.

| swap | old version swapped in | coherent version replaced |
|---|---|---|
| `scenes` | a real training frame's labelled objects (400 frames, at most 8 objects): their class, range and Doppler. Azimuth, speed (at least the radial one, as `tuned._from_label`), side, RCS and body are drawn with coherent's class models. | the statistical sampler (empty probability, 1–2 objects, class weights, uniform range) |
| `strength` | each object's strongest scatterer set to an SNR drawn once per object, N(16, 2) dB; offsets target 0.0 dB, static 4.5 dB | the link budget from the object's RCS (offsets 0) |
| `background` | the old static scene: 2,500 ground scatterers N(−25, 6) dBsm + Poisson(2) poles, the fitted clutter profile, the old SNR; then the fitted range gain added to every map row | the ground (900 scatterers, σ0 −25 dB) and pole model |
| `snr` | the old SNR model, for every scatterer: link budget at the 2-D range − 24·(dep/40°)² + two-way cos² azimuth | reference SNR − 40·log r + Gaussian two-way beam (2.4–5.0 dB lower than the old model at 5–40 m) |
| `windows` | Hann in range, none in Doppler | Hamming / Hamming |
| `labels` | old existence rule: labelled if every return is in view (0.5 m < r < 50 m, \|az\| < 80°), with no SNR cutoff (`label_min_snr_db` is None in the table). Old position: the centre of the box of returns with SNR ≥ 0 dB. The box extent is still the common noise-floor rule, re-centred on that position. | labelled if any return has SNR ≥ 0 dB; the box from the noise-floor rule |

## Unchanged from step 2
- **Sets:** 1,002 + 100 sequences of 12 frames, giving 8,016 training samples. The sequence seeds are the same as coherent's (30,000,000 + i; val 31,000,000 + i).
- **Format, boxes and normalisation:** the same file format and box rule. Each set is standardised by its own training mean/std, then mapped to the real input's mean/std.
- **Recipe:** read from `results/rd_gate/selected.json` at job start.
  - `scripts/rd_swap_train.py` runs `scripts/rd_truth_train.py`'s loop unchanged.
  - Only the source registry and the output folders differ (`data/rd_swap/`, `results/rd_swap/`).
- **Runs:** 1 training seed (seed 1) per swap, 6 runs in total, on shared_a6000, chained.

## Isolation (checked before freezing: `scripts/rd_swap_check.py` → `results/rd_swap/checks.json`)
- **Shared generator:** each sequence draws its static scene and objects from it exactly as coherent does, so all later draws are coherent's, including render noise and phases. A swapped part is drawn from a second generator (seed 10⁹ + the sequence seed).
- **No swap reproduces the step-2 coherent set.** On the first 20 sequences:
  - boxes are identical
  - maps match to GPU float-summation order: max 0.016 dB, 99.9th percentile 0.0014 dB, built on an A5000 vs the original's A6000
  - the same code run twice differs by 4e-6 dB
- **Per swap, first 20 training seeds:** what differs from coherent, counted as the number of sequences in which the part differs.

| swap | render noise | static geometry | static level | object geometry | object level | boxes |
|---|---|---|---|---|---|---|
| scenes | 0 | 0 | 0 | 17 | 17 | 17 |
| strength | 0 | 0 | 20 | 0 | 15 | 14 |
| background | 0 | 20 | 20 | 0 | 0 | 0 |
| snr | 0 | 0 | 20 | 0 | 15 | 15 |
| windows | 0 | 0 | 0 | 0 | 0 | 12 |
| labels | 0 | 0 | 0 | 0 | 0 | 11 |

- **Expected counts below 20:** the rest are sequences without objects (scenes: 3 where both sides are empty), or sequences whose boxes happen not to change.
- **Strength:** the object-level change is one constant per object and frame.
- **Labels:** the maps are identical, up to float order (8e-6 dB).
- **Windows:** the maps change through the windows only; every scatterer is identical.

## Caveats (stated before any run)
1. **`strength` was not part of step 2's tuned set.** The CARRADA "contrast" switch was dropped by its own ablation (`results/tuning/best.json`), so step-2 tuned used the link budget. The swap uses the table's fitted values as instructed. Its 4.5 dB static offset also raises the background.
2. **`background`:**
   - The old static scene is placed bin for bin: x and y are scaled by 0.1953 / 0.2, so the per-row clutter profile and range gain fall on the rows they were fitted to.
   - It is at the old SNR, rendered by the coherent renderer.
   - Static phases stay fixed over a sequence, as the coherent renderer does. The old simulator re-drew all phases every frame; that is rendering, not background, so it is not swapped.
   - The range gain was fitted to correct the old simulator's maps, not coherent's.
3. **`snr`:** it applies to all scatterers, background included. It is mostly a 2.4–5 dB rise relative to the fixed noise floor.
4. **`windows`:** box extents follow the windows through the common noise-floor rule, so the boxes change with this swap.
5. **`labels`:**
   - With no SNR cutoff, objects buried in noise get labels. If none of an object's returns is ≥ 0 dB, its box is the strongest scatterer's cell.
   - The position change only re-centres the box, by about a cell at most; existence is the main change.
   - The in-view range is coherent's grid (50 m), not the old 51.2 m.
6. **`scenes`:**
   - It carries real label statistics from the 50 tuning sequences, as step-2 tuned did.
   - Objects whose label range leaves no safe trajectory (coherent's clearance rule, 128 draws) are dropped; the count is recorded in `info.json`.
   - Speeds, RCS and bodies are coherent's.
7. **One seed:** each swap is one training seed. The threshold is 2 SD of a single coherent run.

## Reported for every swap run
From the final checkpoint, on real val only:
- the primary score
- per-class primary for pedestrian, cyclist and car (centre AP averaged over radii 1/2/4)
- the class-agnostic centre AP at radius 4: classes merged in both detections and labels

The first two are in `results/rd_swap/val/<run>.json`. The third is computed afterwards from `final.pt` by `scripts/rd_swap_report.py`.

Only the primary score decides "matters". The rest is reported.

## Prediction (Ari, 2026-12-04, before any run)
The **windows** swap should raise the **car** score. Real cars show Doppler sidelobe streaks, and coherent cars are compact (step-2 sanity check: coherent car primary 0.050 vs real-trained 0.437).

## Dataset statistics (built 2026-12-04, before any run)
| set | frames with objects (train) | objects by class (train: ped / cyc / car) | median box, range × Doppler cells (ped / cyc / car) |
|---|---|---|---|
| real CARRADA train | 0.539 | 1446 / 1240 / 2632 | 5×5 / 7×7 / 15×10 |
| coherent (step 2) | 0.498 | 1726 / 1145 / 2457 | 5×7 / 8×10 / 22×4 |
| swap_scenes | 0.486 | 1381 / 984 / 2439 | 5×10 / 8×16 / 19×6 |
| swap_strength | 0.546 | 2400 / 1248 / 2545 | 6×11 / 11×20 / 22×3 |
| swap_background | 0.498 | 1726 / 1145 / 2457 | 5×7 / 8×10 / 22×4 |
| swap_snr | 0.524 | 2052 / 1228 / 2527 | 6×8 / 8×15 / 23×5 |
| swap_windows | 0.498 | 1726 / 1145 / 2457 | 6×9 / 8×10 / 22×5 |
| swap_labels | 0.541 | 2400 / 1236 / 2468 | 4×4 / 7×7 / 22×4 |

- **Every set:** 8,016 training samples and 800 val samples.
- **background and windows:** same labelled objects as coherent; only the maps change. Under windows the box extents change too.
- **scenes, dropped objects:** **50** real-label objects in the 1,002 training sequences and **7** in the 100 val sequences were dropped. Their label range left no safe trajectory under coherent's clearance rule, for example a car closer than its 2 m clearance plus body radius, so they are absent from both map and labels.
- **Files:** `info.json` in each set folder (`code_md5` 0c117d7a…).

# Step 4b: reverse swaps (added 2026-12-04, before any reverse run; Ari's instruction)

## Question and rule
- **Setup:** the old tuned simulator, exactly as in step 2 (`results/tuning/best.json` CARRADA switches: processing, range_gain, scenes, label, body, clutter_profile), with exactly ONE component taken from coherent. The same 6 components.
- **Runs:** same set size, seeds, format, recipe and real-val scoring; 1 training seed (seed 1) per swap. Never test.
- **Reference:** the **tuned mean, 0.1202** (seeds 1–3: 0.1249 / 0.1170 / 0.1186).
  - The threshold stays **0.042** (2 × the coherent seed SD), as fixed for step 4. The tuned seeds' own SD is 0.004.
  - A reverse swap matters if |rev − 0.1202| > 0.042.
  - The difference to tuned seed 1 (0.1249) is reported too.
- **Reported:** the same fields as the one-way swaps (primary, per-class primary, class-agnostic centre AP@4).

## The six reverse swaps (`src/rd_reverse.py`)
| swap | coherent version taken | old tuned version replaced |
|---|---|---|
| `rev_scenes` | coherent's statistical sampler: empty probability, 1–2 objects, class weights, range 3–45 m, ±60°, class speeds, heading kinds, safe trajectories. Objects are placed bin for bin (positions × 0.2 / 0.1953). Bodies are tuned's. | real-label scenes |
| `rev_strength` | coherent's object RCS, drawn once per object: N(−4, 4) / N(2, 4) / N(10, 4) dBsm for pedestrian / cyclist / car. Each scatterer is shifted by (coherent draw − old nominal). | car 10 dBsm; person and rider U(−10, 5) dBsm, drawn every frame |
| `rev_background` | coherent's ground (900 scatterers, σ0 −25 dB) and poles at coherent's SNR, placed bin for bin | old static scene + clutter profile + range gain (both removed) |
| `rev_snr` | coherent's SNR model for every scatterer: reference SNR − 40·log r + Gaussian two-way beam, receiver/ADC noise. Ranges are taken bin for bin, z = 0. | link budget − 24·(dep/40°)² + cos² azimuth |
| `rev_windows` | Hamming / Hamming | Hann / none |
| `rev_labels` | coherent's existence rule: any return with SNR ≥ 0 dB and a label range inside the grid. Coherent's position: range is the SNR-power-weighted mean of the detectable returns, Doppler is the object centre's radial velocity. The extent comes from the common noise-floor rule, re-centred on that position. | the old in-view rule; the noise-floor box |

## Caveats (reverse)
1. **`rev_strength` is not the mirror of the one-way strength swap.** The old tuned set has no per-object SNR draw (contrast was dropped for CARRADA). Its strength is the link budget from its own RCS model, so the component taken from coherent is coherent's RCS distribution.
2. **The old renderer re-draws phases every frame.**
   - With the same scatterer count (strength, snr, windows, labels), the phase draws are the baseline's.
   - `rev_scenes` and `rev_background` change the count, so their phases come from the second generator.
   - The noise maps are identical in every swap.
3. **`rev_background`** also removes the range gain: in the one-way swap it was part of the background.
4. **The tuned maps** have white (unwindowed) noise, unlike coherent's windowed ADC noise. This is the old renderer's and is not swapped by `rev_windows`.

## Checks (`scripts/rd_swap_check.py --reverse` → `results/rd_swap/checks_reverse.json`)
- **No swap reproduces the step-2 tuned set:** on the first 20 sequences, boxes are identical and maps are within 0.00045 dB.
- **Sequences (of 20) where a part differs from tuned:**

| swap | noise | phases | static geometry | static level | object geometry | object level | map | boxes |
|---|---|---|---|---|---|---|---|---|
| rev_scenes | 0 | 20 | 0 | 0 | 17 | 17 | 20 | 17 |
| rev_strength | 0 | 0 | 0 | 0 | 0 | 9 | 9 | 8 |
| rev_background | 0 | 20 | 20 | 20 | 0 | 0 | 20 | 0 |
| rev_snr | 0 | 0 | 0 | 20 | 0 | 9 | 20 | 8 |
| rev_windows | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 8 |
| rev_labels | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |

Tuned sequences with a visible object: 9 of these 20.

## Dataset statistics (reverse)
Built 2026-12-04, before any reverse run. The jobs are chained after one-way job 23812.

| set | frames with objects (train) | objects by class (train: ped / cyc / car) | median box, range × Doppler cells (ped / cyc / car) |
|---|---|---|---|
| real CARRADA train | 0.539 | 1446 / 1240 / 2632 | 5×5 / 7×7 / 15×10 |
| tuned (step 2) | 0.505 | 1520 / 1010 / 2462 | 5×12 / 8×21 / 20×21 |
| rev_scenes | 0.581 | 2589 / 1266 / 2860 | 5×9 / 9×7 / 7×11 |
| rev_strength | 0.505 | 1520 / 1010 / 2462 | 5×11 / 8×29 / 20×21 |
| rev_background | 0.505 | 1520 / 1010 / 2462 | 5×12 / 8×21 / 20×21 |
| rev_snr | 0.505 | 1520 / 1010 / 2462 | 5×9 / 7×17 / 18×14 |
| rev_windows | 0.505 | 1520 / 1010 / 2462 | 5×9 / 7×15 / 20×7 |
| rev_labels | 0.546 | 1519 / 1051 / 2844 | 5×12 / 8×21 / 19×23 |

- **Every set:** 8,016 training and 800 val samples. Each set's `code_md5` matches the code at cf5d0ed.
- **rev_scenes:** cars are short in range (median 7 cells). Coherent's sampler draws approach, recede and crossing headings equally, and a crossing car shows its side.
- **rev_labels:** it labels more objects. Coherent's existence rule needs only one return ≥ 0 dB, not the whole object in view.

# Realism scores (added 2026-12-04, before the job runs; Ari's instruction)
- **Script and output:** `scripts/rd_realism.py` → `results/rd_realism/<set>.json`, `summary.json`.
- **Sets:** coherent, tuned, spec, blobs, the 6 one-way and the 6 reverse swaps.
- **Inputs:** the training samples each detector sees.
- **Reference:** the **real CARRADA training split only**; val and test are never loaded.
- **Scores:**
  1. **FID / KID, Inception:**
     - Input: the sample's last frame, mapped to [0, 1] with the real training split's 0.5 / 99.9 percentiles (clipped), copied to 3 channels, at 299 × 299. 2048-d pool3 features.
     - Network: `src/fid_inception.py`, torchvision Inception3 with the FID pooling changes, loading the standard FID weights `pt_inception-2015-12-05`. Parity with the pytorch-fid package is not checked: its code could not be run here.
  2. **FID / KID, radar features:** the real-trained gate detector (seed 1), its U-Net bottleneck, global average pooled, on the 5-frame sample. This encoder was trained on the reference split itself.
  3. **KID:** unbiased MMD², cubic polynomial kernel, 100 subsets of 1,000; mean and SD.
  4. **Domain classifier, real vs synthetic:**
     - Model: a small CNN on the 5-frame sample, 3,000 steps, balanced batches, seed 0.
     - Fit on 2/3 of each side's sequences; scored on the held-out third. Reported: AUC and balanced accuracy.
  5. **The earlier realism score** (`docs/notes/2026-11-01-realness-score.md`):
     - Measures: texture, contrast and label agreement; per-measure Wasserstein / real SD; group means.
     - Score: the unfitted sum of the 3 groups (higher = less real).
- **Floor:** a real-vs-real row (real training split, halves by sequence) for every score.
- **Use:** no decision rule. The scores are reported next to the step-2 and step-4 real-val scores.
- **Smoke test (2026-12-04, 200 classifier steps, not the reported run):**
  - real vs real: Inception FID 3.9, domain AUC 0.53, earlier score 0.45
  - coherent: Inception FID 189, domain AUC 0.99, earlier score 4.64
