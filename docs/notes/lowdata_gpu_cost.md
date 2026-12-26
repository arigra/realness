# Low-data arms a, b, c: GPU cost check (2026-12-26, CPU only)

Question: to complete arms a (real-N only), b (coherent → real-N) and c (gen_nN → real-N) at N = 25, 50, 100, 250 with
seeds 1–3, which runs exist, which pretrains are needed, and what does the rest cost? Rule: **every seed uses its own
pretrain checkpoint** (seed s of an arm = pretrain seed s + fine-tune seed s).

## Measured costs (A6000, `~/jobs/logs`)

| Run | median s/step | steps | wall time |
|---|---|---|---|
| 50k-step truth / pretrain (e.g. eng_obj_cyc s3, real_bg_simobj s3, ladder bg_patch_all s1) | 0.148–0.150 | 50,000 | **≈ 2.1 h** (consecutive jobs of one lane finish 2 h 03–07 min apart; includes 10 real-val + synthetic-val checkpoints) |
| 5k-step fine-tune (gc_ft25c, gc_ft250b, rc_ft_b_s2) | 0.148–0.152 | 5,000 | **≈ 0.25 h** (0.21 h of steps + 10 val checkpoints + loading) |
| 55k-step real-only control (a55k) | ≈ 0.15 | 55,000 | ≈ 2.3 h |

## Pretrain checkpoints (each seed its own)

| Arm | Pretrain | s1 | s2 | s3 | How the task gets it |
|---|---|---|---|---|---|
| a | none (random init) | – | – | – | – |
| b | `data/rd_truth/runs/coherent_unet_lr0.001_e200_s<s>/final.pt` | exists | exists | exists | `rd_journal.INIT["b"]` formats the seed; shared by every N |
| c | `data/rd_gen/runs/gen_n<N>_unet_lr0.001_e200_s<s>/final.pt` | exists (all 4 N) | **missing (4 N)** | **missing (4 N)** | `rd_journal.task curve c N s` first runs `rd_gen_train.py --source gen_n<N> --seed s` (50k steps; skipped if complete), then the fine-tune |

Verified from the job logs ("initialised from …"): every existing fine-tune loaded its own seed's checkpoint
(ft_c_nN_s1 ← gen_nN_s1; ft_b_n25_s2/s3 ← coherent_s2/s3; ft_b_nN_s1 ← coherent_s1).
**Arm c therefore needs 8 new 50k-step detector pretrains** (gen_n25/50/100/250 × seeds 2, 3) on the existing
generated sets. No generator is retrained and no set is regenerated: `rd_gen_real_scenes.build` only asserts that the
cached set exists. All four gen_nN sets are present, and seed 1 used them.

## Status and remaining cost per arm

| Arm | N | s1 | s2 | s3 | New runs | GPU-h |
|---|---|---|---|---|---|---|
| a | 25, 50 | done | queued (curve_a jobs) | queued | 0 (already queued: 4 × 0.25 = 1.0) | 0 |
| a | 100, 250 | done | to run | to run | 4 fine-tunes | 1.0 |
| b | 25 | done | done | done | 0 | 0 |
| b | 50, 100, 250 | done | to run | to run | 6 fine-tunes | 1.5 |
| c | 25, 50, 100, 250 | done | to run | to run | 8 pretrains + 8 fine-tunes | 8 × 2.1 + 8 × 0.25 = **18.8** |
| **total** | | | | | | **21.3** (+ 1.0 already queued) |

Arm c is 88% of the cost. A cheaper option (Ari decides; not the default) is c at N = 25 and 100 only:
4 × 2.35 = 9.4 GPU-h.

## The rest of the new queue (for `scripts/rd_journal_v2.py`)

| Block | Runs | GPU-h |
|---|---|---|
| Supervision ablation: abl_E1, abl_E2, abl_patch_simboxes × s1–3 | 9 × 50k | 18.9 |
| real_scene_patch s2–3 | 2 × 50k | 4.2 |
| real_bg_simobj s3 | exists (val JSON); s2 = held job 30917, not touched | 0 |
| Low-data a/b/c (above) | 18 fine-tunes + 8 pretrains | 21.3 |
| Real-subset resampling (curve2: a, b × N 25, 50 × draws 1, 2 × s1–3) | 24 fine-tunes | 6.0 |
| Compute-matched 55k-step control (a55k: N 25, 50 × s1–3) | 6 × 55k | 13.8 |
| **total** | | **≈ 64 GPU-h** (≈ 32 h wall time on 2 lanes) |
