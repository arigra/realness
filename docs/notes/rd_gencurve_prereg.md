# How much real data does the generator need to be worth it? Data-size curve (pre-registration, 2026-12-22, before any job)

Ari: a generator matters only if N real sequences plus the generator beat the same N real sequences alone. One seed throughout; real val only, never test.

**Subsets.** N in {25, 50, 100, 250} of the 1,005 CARRADA train sequences (radSeq's 8-frame windows): radSeq `scripts/make_radial_subset.py`, the first N of one fixed permutation (numpy `default_rng(0)`), so the subsets are nested (25 in 50 checked); the indices are in each `radSeq/data/carrada_seq_n<N>/DONE`. N = 50 is October's subset.

**Generator per N** (`scripts/rd_gencurve_dit.py`): radSeq's simulator-pretrained DiT, patch 16, `carrada_pre_p16/epoch_0040.pt` raw (the snapshot carrada_ft_p16 came from), fine-tuned on only the N sequences with October's n50 recipe (`carrada_ft_p16.yaml`, 384 epochs, snapshot every 32), capped at the full-data fine-tune's 9,625 steps (N = 250: 300 epochs, snapshot every 25). Snapshot chosen by radSeq's realism sweep on val half A, gate on half B (recorded: pass/fail). N = 50 reuses October's carrada_ft50_p16 (same recipe, subset and sweep; chosen ep32 raw, gate passed).

**Generated set per N** (`scripts/rd_gen_real_scenes.py --source gen_n<N>`): 8,016 five-frame samples (2,004 draws, 100 DDIM steps, eta 1) of the N sequences' own object lists, resampled; labels = CARRADA's boxes of those frames. Nothing outside the N enters (the DiT, its normalisation statistics and the lists come from the N only).

**Detectors** (the truth-test detector and recipe: U-Net CenterNet, AdamW lr 1e-3, cosine, 5% warmup, batch 32, Doppler flip):
- pretraining = the standard truth test, 50,000 steps: on gen_n<N> (also reported as its synthetic-only truth score) and on coherent (shared: the existing `coherent` seed-1 run);
- fine-tuning, **5,000 steps for every arm** (fixed now: 10% of the truth-test length; full-data real training is at 0.47 after 5,000 steps in the gate runs), on real-N = the N sequences' 4N five-frame samples from the realness real cache (`scripts/rd_real_n50.py --n`):
  (a) from random init; (b) from the coherent detector; (c) from the gen_n<N> detector (`scripts/rd_gencurve_ft.py`). Real val at every 500 steps; the final checkpoint is the result.

**Reading** ("matters" = 0.042, as before): per N, the generator is worth it if (c) beats (a) by more than 0.042; (c) vs (b) says whether it beats the simulator. The curve: (c) − (a) over N.
**Expected (Claude):** (c) − (a) largest at N = 25 and shrinking with N; (c) beats (b) at no N by more than 0.042.

**Also run:** gen_real_scenes seed 2 (end of a chain). Progress: `python3 scripts/rd_gencurve_report.py`.
