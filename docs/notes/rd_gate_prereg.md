# RD gate: pre-registration (step 1 of the RD-only study)

Frozen at commit: `3e0c29633c0a3309e954f3f3f0dd6b5189c5a5cd` (code, config and this note; first freeze 14350ea had the unnormalised threshold). Decided by Ari on 2026-11-30.
Nothing below changes after the first grid run. A fallback gets its own config and note.

## Outcome (added 2026-12-02, after the gate was decided)
- **Grid (seed 0, val primary):** lr 3e-4 / 100 epochs 0.4133, 3e-4 / 200 0.4510, 1e-3 / 100 0.4391, **1e-3 / 200 0.4713 (selected)**.
- **Gate: PASS.** The selected recipe, seeds 1 and 2, scored val primary **0.4561 / 0.4746** against the bar of **0.4016**. Both pass, so no seed 3 was needed.
- **One-time test evaluation** (run 2026-12-02, after `results/rd_gate/gate.json` was written):
  - ours (seeds 1 / 2): primary **0.3716 / 0.3768**, box AP@0.3 0.485 / 0.495
  - TMVA-Net projected: primary **0.3286**, box AP@0.3 0.431
  - Test is reported only; it decided nothing.
- **Observations:**
  - Every run of the selected recipe reached its val level by 10% of training (seed 0: 0.508 at 10%, 0.471 at the end), so the later epochs added nothing on val.
  - Test is lower than val for both models; TMVA-Net's mIoU drops similarly (val 0.668, test 0.563).
- **Files:** everything is in `results/rd_gate/`: `val/`, `runs/*/val_curve.jsonl`, `selected.json`, `gate.json`, `test/`.

## Question
Can one common RD-only detector stand in for the official detectors as "the truth"? It must first match projected
TMVA-Net on real CARRADA:
- **Pass:** each gate seed reaches, on **val**, ≥ 0.90 × (TMVA-Net's primary ÷ the GT round-trip ceiling).
  - The ceiling is what the val ground-truth masks score through the final converter settings. Even a perfect segmentation loses that much in the conversion, so TMVA-Net's score is divided by it.
  - **Ceiling = 0.9695. Adjusted threshold = 0.90 × 0.4326 ÷ 0.9695 = 0.4016.** This replaces the 0.3893 of the first freeze (Ari, 2026-11-30, before any run).
- **Seeds split:** run seed 3; then 2 of 3 must pass.
- **Test:** scored **once**, after the gate is decided, for the detector that passed and for TMVA-Net. Test is reported only; it decides nothing.

## Data
- **Splits:** CARRADA's official ones (`data_seq_ref.json`: 18 / 6 / 6 sequences).
- **Samples:** exactly MVRSS's samples, which is each sequence minus its first 4 frames: train 8,016, val 2,424, test 2,106.
- **Input:** frames t-4 … t of `range_doppler_processed` (256 range × 64 Doppler), with MVRSS's normalisation (`(x - 37.595) / (119.083 - 37.595)`).
- **Labels:** CARRADA's RD boxes (`annotations/box/range_doppler_light.json`), inclusive cells, classes pedestrian / cyclist / car. Doppler is not wrapped; the labels are clipped at the edges.

## Metric (`src/rd_metric.py`, unit-tested)
- **Centre AP** at radius ρ ∈ {1, 2, 4} cells:
  - Detections are matched per frame, highest score first, to the nearest unmatched same-class box centre within ρ.
  - AP is all-point interpolated over the whole split.
- **Box AP** at IoU {0.1, 0.3, 0.5}: the same matching, on inclusive-cell IoU.
- **Class mean:** taken over classes with at least one object in the split.
- **Primary score (gated):** the class mean of centre AP, averaged over ρ ∈ {1, 2, 4}. Box AP@0.3 is reported, not gated.
- **Radii:** CARRADA cells are 0.195 m × 0.42 m/s. RADDet and RADIal radii are declared in their own phases.

## Yardstick: TMVA-Net projected to RD objects
- **Model:** the official MVRSS code and our reproduced checkpoint `benchmarks/runs/carrada/final_model.pt` (epoch 300). Inputs are RD, RA and AD, five frames.
- **Dump:** its RD softmax, saved by `scripts/rd_yardstick_tmvanet.py`. Recomputed from that dump, val RD mIoU is 0.66836, against 0.66835 from MVRSS's own Tester.
- **Converter (`src/rd_yardstick.py`):**
  1. Per class, take connected components of the class region. Same-class fragments within 2·join[c] cells are joined.
  2. Score = mean or max of P_c.
  3. Box = the component's bounding box shrunk by 2 cells per side. TMVA-Net's training masks are the boxes plus a 2-cell margin; a side at the map border is not shrunk.
  4. Centre = the box centre, or the P_c-weighted centroid.
- **join per class:** calibrated on the **val ground-truth masks** (labels only) to best recover the val boxes. Result: pedestrian 0, cyclist 4, car 6 cells.
- **Variant:** (region = argmax / P_c ≥ 0.3 / ≥ 0.5) × (score mean / max) × (minimum size 1 / 4) × (centre box / weighted), 24 variants. Chosen on val to maximise TMVA-Net's own score.
- **Chosen:** `thr0.5_mean_min1_box`. **TMVA-Net val primary = 0.4326.** Box AP@0.3 is 0.580.
- **GT round-trip ceiling:** the val ground-truth masks through the final converter (join 0/4/6, argmax, box centre) score **0.9695** (pedestrian 0.921, cyclist 1.000, car 0.987). The converter costs a perfect segmentation 3 points.
- **Gate threshold = 0.90 × 0.4326 ÷ 0.9695 = 0.4016** (`scripts/rd_gate_report.py gate` computes it from `results/rd_gate/`).

## Detector and recipe (`configs/rd_gate.yaml`, `src/rd_detector.py`, `scripts/rd_train.py`)
- **Model:** CenterNet with per-class centre heatmaps, extent (range, Doppler) and sub-cell offset. Targets and losses follow the CenterNet paper: Gaussian radius for IoU 0.7, focal loss + 0.1·L1 extent + L1 offset.
- **Primary backbone:** the realness U-Net (circular in Doppler), width 64, stride 1 output, 3.47 M parameters.
- **Optimiser:** AdamW, weight decay 1e-4, batch 32, linear warmup 5% then cosine to 0, gradient clip 5, bf16.
- **Augmentation:** Doppler mirror (p = 0.5) only.
- **Model kept:** the final checkpoint, no early stopping. Checkpoints every 10%, used for curves only. 50 detections are kept per frame.
- **Tuning grid (seed 0):** lr {3e-4, 1e-3} × epochs {100, 200}. Selection is by val primary (ties: lower lr, then fewer epochs), via `scripts/rd_gate_report.py select`.
- **Gate:** seeds 1 and 2 of the selected configuration (seed 3 if they split).
- **Fallbacks, in this order, only if the gate fails:**
  - (a) ResNet-18 + top-down decoder, stride 2 (built, untested in training)
  - (b) a YOLO-style RD detector (not built)

## Stated asymmetries and conventions
- **Input views:** TMVA-Net reads RD + RA + AD; ours reads RD only. The yardstick sees more than our detector.
- **The 2-cell shrink:** undoes the mask margin, so TMVA-Net's box AP is not penalised for its label convention.
- **Unlabelled clutter:** CARRADA labels only the recorded moving objects. Detections on other, unlabelled reflectors count as false positives, and they do so equally for both models.

## Deviations from the approved plan (2026-11-30, all before any training run)
1. **Converter:** per-class fragment join and box centre added (details below). The variant grid grew from 12 to 24 (the centre type).
2. **Threshold:** normalised by the GT round-trip ceiling of that converter (0.3893 → 0.4016), decided by Ari.
3. **Hardware:** the gate chain (4 grid runs, then seeds 1 and 2) was moved from shared_a5000 to shared_a6000 (RTX A6000) before job 1 started, by overriding the partition at submission. `~/jobs/rd_gate.sh` itself still names shared_a5000. Code, recipe and data are unchanged; only the GPU model differs from the A5000 used for the timing and verification runs.

## Found during verification (2026-11-30): a change to the planned converter
- **What was planned:** plain components with the P-weighted centroid.
- **What failed:** fed the ground-truth masks, it scores only 0.70.
  - The dense masks are often split into fragments: 16% of val objects, mostly cars, because the masks look like dilated sparse points.
  - The masks' pixel mass is not centred on the box.
- **The fix:** two additions, the per-class join and the box centre. They are calibrated on labels only, before any of our runs. The only effect is to raise the yardstick's score (0.70 → 0.97 on perfect masks), which makes the gate harder, not easier.

## TMVA-Net validation is unstable during training (MVRSS property, for the record)
TMVA-Net's val mIoU logged during training alternates between about 0.48 and 0.67 from one pass to the next, even at
the end with a tiny learning rate. The likely cause is that MVRSS trains sequence by sequence, so BatchNorm running
statistics follow the last sequence trained. The fixed checkpoint used here (final, epoch 300) sits in the good mode:
val mIoU 0.668; the best-precision model has 0.664.

## Open items for later phases (not part of the gate)
- **RADDet, Doppler edge:** a rule for boxes crossing the Doppler edge (about 20%; some span all 64 bins).
- **RADDet, split contamination:** the official model was trained on the random split, which shares scenes with realness's scene-disjoint test split.
- **RADIal, DDMA copies:** the labels are the Tx0 copy only.
- **RADIal, frame gaps:** 17% of adjacent labelled samples are not consecutive frames.
- **Radii:** per-dataset cell radii for RADDet and RADIal.

## Verification done before freezing
Results are in `results/rd_gate/checks.json`.
- **Metric unit tests:** `tests/test_rd_metric.py`, 8 tests passing.
- **Frame alignment:** the TMVA-Net dump and the RD cache cover the same frames in the same order.
- **mIoU match:** recomputed from the dump, as above.
- **GT round trip:** plain converter 0.696, calibrated 0.969.
- **Overfit check:** 64 train frames with objects, 400 steps: centre AP@2 0.995, box AP@0.3 0.995 (`results/rd_gate/checks/`).
- **Timing:** about 0.16–0.22 s/step on an A5000, so about 1.1–1.5 h per 100 epochs, plus checkpoint evaluations.
