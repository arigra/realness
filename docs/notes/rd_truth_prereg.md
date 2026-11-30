# RD study step 2: CARRADA truth runs (pre-registration)

Prepared 2026-11-30 on Ari's instructions, before any step-2 run. The frozen commit is recorded in the next commit;
see `git log -- docs/notes/rd_truth_prereg.md`. Gate: `docs/notes/rd_gate_prereg.md`.

## Question
How well does the common RD detector do on **real** CARRADA when it is trained **only** on synthetic CARRADA data from:
- **coherent:** the new simulator
- **tuned:** the old tuned simulator
- **spec:** the spec simulator
- **blobs:** crude Gaussian blobs with no physics

How these numbers are compared and interpreted is Ari's decision and is not fixed here. They are scored on real val only; the test split is reserved for the final comparison.

## Recipe
- **Recipe source:** the recipe the gate selected from its grid. Each job re-runs `scripts/rd_gate_report.py select` at start, which recomputes the selection from the grid's val results and refuses if it changed. `scripts/rd_truth_train.py` then reads backbone, lr and epochs from `results/rd_gate/selected.json`. On 2026-11-30 that is: U-Net, lr 1e-3, 200 epochs (grid val primary 0.4713).
- **Everything else:** from `configs/rd_gate.yaml`, unchanged. The training loop is the gate's (`scripts/rd_train.py` functions, imported, not modified).
- **Data:** no real map in training. Checkpoints every 10%; the final checkpoint is the result. No early stopping, no selection.
- **Runs:**
  - coherent × 3 (training seeds 1, 2, 3)
  - tuned × 1, spec × 1, blobs × 1 (seed 1)
  - All on one fixed synthetic set per source.

## Scoring
- **Every checkpoint:** scored on the **real CARRADA validation split** (2,424 samples) with the gate's metric (`src/rd_metric.py`). It is also scored on the source's own synthetic val set, for monitoring only.
- **Outputs:** the curve is in `results/rd_truth/runs/<name>/curve.jsonl`. The result is the final checkpoint's real-val scores, in `results/rd_truth/val/<name>.json` (primary = class-mean centre AP over radii 1/2/4; box AP reported).
- **Test:** never loaded by step 2's code.

## Synthetic training sets (`src/rd_synth.py`; data under `radar data/simulations/…/carrada/<source>/rd_task/`)
- **Format:** the same file format and grid as the real RD-task cache. 256 × 64, row 0 near, Doppler bin 32 = zero, approaching above, which is the orientation of CARRADA's maps. Classes are pedestrian / cyclist / car; boxes are inclusive cells.
- **Size:** each set has 8,016 five-frame training samples, the same as the real CARRADA training split.
  - **coherent, tuned, spec:** 1,002 sequences of 12 frames (frames 5–12 of each are samples), from each simulator's own scene model. Seeds are 30,000,000 + i (val: 31,000,000 + i). The monitoring val set is 100 more sequences (800 samples).
  - **blobs:** the real training split's own sequences and frames. Each real box becomes a Gaussian blob of peak 6 over unit white noise (σ = box size / 4 per axis) at its centre; the labels are the real boxes. Its monitoring set is the same frames with new noise, every 10th sample.
- **Simulators as delivered:**
  - **coherent:** `src/coherent_sim.py` CarradaSimulator, default spec and scenario.
  - **spec:** `src/carrada_sim.py`.
  - **tuned:** `src/tuned.py` with `results/tuning/best.json`'s CARRADA switches: processing, range_gain, scenes, label, body, clutter_profile. Its "scenes" draws starting objects from the labels of the 50 real training sequences used for tuning.
  - Each simulator decides which objects are labelled.
- **Boxes (added; the simulators output only a label point):**
  - The box is the bounding box of the RD cells where the object's own return is above the noise floor, matching how CARRADA's boxes enclose the RD cells found on an object.
  - Each scatterer counts if its peak-cell SNR (the simulator's own) is ≥ 0 dB; if none does, the strongest counts. Each counting scatterer extends k cells along each axis, where k is the largest offset at which its leakage through that simulator's window still leaves it ≥ 0 dB.
  - Leakage uses the exact windowed-DFT response, taking the envelope over sub-bin positions. Windows: coherent Hamming/Hamming, spec Hamming/Hamming, tuned Hann/none.
  - Doppler is clipped, not wrapped.
  - The task's object centre is the box centre, as for real CARRADA. This replaces each simulator's own label point, but the same rule applies to all simulators.
  - First version (not used): a box around the scatterer points only. It gave cars 1 Doppler cell (real median 10), because a rigid car's scatterers share one velocity and the window spread was ignored.
- **Input scale:** each source is standardised by the mean/std of its own training frames (dB), then mapped to the mean/std of the real training input, the gate's MVRSS-normalised maps. This matches every earlier realness study, where each source was normalised by its own statistics. Only these two real numbers enter the synthetic data.

## Dataset statistics
| set | frames with objects (train) | objects by class (train: ped / cyc / car) | median box, range × Doppler cells (ped / cyc / car) |
|---|---|---|---|
| real CARRADA train | 0.539 | 1446 / 1240 / 2632 | 5×5 / 7×7 / 15×10 |
| coherent | 0.498 | 1726 / 1145 / 2457 | 5×7 / 8×10 / 22×4 |
| tuned | 0.505 | 1520 / 1010 / 2462 | 5×12 / 8×21 / 20×21 |
| spec | 0.567 | 2064 / 2284 / 2340 | 5×6 / 9×9 / 9×5 |
| blobs | 0.539 | 1446 / 1240 / 2632 | 5×5 / 7×7 / 15×10 |

## Hardware and time
- **Hardware:** shared_a6000 (RTX A6000), one job at a time, chained after gate job 21862.
- **Time:** about 0.15 s/step there, and 50,000 steps per run (200 epochs × 250 steps), so about 2.1 h per run plus checkpoint scoring on two val sets. Six runs come to about 13–15 h.

## Open points for Ari
- The blob peak (6 × noise std) and width (σ = box/4) are arbitrary choices for a crude control.
- tuned and blobs carry real label statistics: tuned starts its objects from real training labels, and blobs reuses the real boxes. coherent and spec draw scenes from their own scenario models, built from the CARRADA paper's tables.
- Step 2 runs whatever the gate decides; read its results in light of `results/rd_gate/gate.json`.
