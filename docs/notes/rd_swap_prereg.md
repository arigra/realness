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
