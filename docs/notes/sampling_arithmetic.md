# Sampling arithmetic (2026-12-26; counts checked against the caches)

## Units

| Unit | Definition | CARRADA train | CARRADA val |
|---|---|---|---|
| recording | one CARRADA sequence (MVRSS split) | 18 (170–1,017 frames) | 6 (157–704 frames) |
| frame | one RD map, 256 range × 64 Doppler | 8,088 | 2,448 |
| 5-frame sample | detector input: frames t−4..t of one recording, label = boxes of frame t; t ≥ 4 (MVRSS drops the first 4 frames) | **8,016** (= 8,088 − 18 × 4) | **2,424** (= 2,448 − 6 × 4; the scored set) |
| 8-frame window | radSeq's unit ("sequence" in the low-data arms): frames 8j..8j+7 of one recording, stride 8, no overlap, remainder dropped | **1,005** | 304 |

Stride/overlap: real 5-frame samples use stride 1, so consecutive samples share 4 of 5 frames; windows use stride 8 and
do not overlap. Inside one window there are 4 samples (t = 4, 5, 6, 7), which again share frames.

## Training sets per protocol

| Set | Source units | Samples per unit | Distinct samples | Training samples | Steps/epoch (batch 32) | Epochs | Steps |
|---|---|---|---|---|---|---|---|
| real (truth, gate recipe) | 18 recordings, all frames | every t ≥ 4 | 8,016 | 8,016 | 250 | 200 | **50,000** |
| simulator sets (coherent, tuned, spec, swaps, engine, recipes, steps 5–8, gap ladder) | 1,002 sequences × 12 frames | t = 4..11 → 8 | 8,016 | 8,016 | 250 | 200 | 50,000 |
| blobs | the 18 real train recordings, blob maps | every t ≥ 4 | 8,016 | 8,016 | 250 | 200 | 50,000 |
| DiT sets (gen_real_scenes, gen_n<N>) | 2,004 drawn 8-frame windows (1,002 label lists × 2; gen_n<N>: N lists × ~2,004/N) | t = 4..7 → 4 | 8,016 | 8,016 | 250 | 200 | 50,000 |
| gen_simscenes_n<N> | coherent's 1,002 sequences cut into windows 0..7 and 4..11 = 2,004 | 4 | 8,016 | 8,016 | 250 | 200 | 50,000 |
| transplant_n<N> | 8,016 composed 5-frame stacks | 1 | 8,016 | 8,016 | 250 | 200 | 50,000 |
| real_n<N> (low-data fine-tune, arms a–e, recipes) | **N 8-frame windows** (first N of a fixed permutation of the 1,005; nested) | t = 4..7 → **4** | **4N** (100 / 200 / 400 / 1,000) | repeated to 8,016 | 250 | 20 | **5,000** |
| a55k control (batch 2, D) | as real_n<N> | 4 | 4N | 8,016 | 250 | 220 | **55,000** |

So a low-data arm with N = 25 sees 100 distinct 5-frame samples (from 25 windows, 200 frames, 13 recordings), each
about 80 times per epoch (8,016 / 100) and ~1,600 times over the 5,000-step fine-tune. Arm b's total compute is
50,000 synthetic + 5,000 real steps = 55,000, hence the compute-matched a55k control.

## Generators (arm c, d; DiT fine-tune on the N windows, batch 8)

| N | windows | DiT epochs | steps (N/8 per epoch) | snapshots |
|---|---|---|---|---|
| 25 | 25 | 384 | 1,152 | every 32 epochs |
| 50 | 50 | 384 | 2,304 | every 32 epochs (radSeq's October model) |
| 100 | 100 | 384 | 4,608 | every 32 epochs |
| 250 | 250 | 300 | 9,300 | every 25 (capped at the full-data fine-tune's 9,625 steps) |

## Evaluation

Real val: 2,424 samples from 6 recordings, every t ≥ 4 (stride 1), 1,801 objects (835 pedestrians, 371 cyclists,
595 cars). Monitoring val of synthetic sets: 800 samples (100 sequences × 8) or 400 (100 windows × 4); never used for
selection. Final checkpoint only.
