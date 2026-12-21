# gen_real_scenes: radSeq's CARRADA DiT through the realness truth test (pre-registration, 2026-12-20, before the job)
1. Set: radSeq's fine-tuned CARRADA DiT (carrada_ft_p16, epoch 32, EMA: the snapshot radSeq's realism study chose; not retrained) draws maps for the real CARRADA train object lists, 100 DDIM steps (250 would take ~40 min; samples checked next to real maps, `results/rd_gen/check_steps.png`), labels = CARRADA's own boxes; 8,016 five-frame samples, standardised like every synthetic set (`scripts/rd_gen_real_scenes.py`).
2. Truth test: the same detector, recipe and settings as every truth run, 1 seed, trained on this set only; real val at every 5,000 steps (as all other runs), written to `results/rd_gen/runs/<name>/curve.jsonl` as each comes in; never test.
3. Reported: primary (class-mean centre AP over radii 1/2/4) and per-class AP, next to real, coherent, tuned, real_scene_simobj and real_scene_patch_all at the same step (`scripts/rd_gen_compare.py`).
4. Expected (Claude): primary above coherent's (3-seed mean 0.165 at the end) by more than 0.042, and below the real-trained detector's (0.456-0.475).
5. Deadline note: a checkpoint result may be what is reported for the meeting; the final checkpoint (50,000 steps) remains the run's result.

## Result (job 28995, A6000)
Real val primary 0.2185 at the final checkpoint (pedestrian 0.295, cyclist 0.171, car 0.189); flat from 10% (0.234). Expectation (Claude) holds: above coherent's 0.165 by > 0.042, below real's 0.467. The job's final write failed on a missing `code_md5` field (fixed); `results/rd_gen/val/` was written from the 100% checkpoint, which is the final weights.
Caveat (Ari): this generator was fine-tuned on all 1,005 real train sequences, the same data as the real-trained detector, so this is a realism score, not evidence of usefulness -> data-size curve, `rd_gencurve_prereg.md`.

## Memorisation check (`scripts/rd_gen_memorisation.py` -> `results/rd_gen/memorisation.json`, `memorisation.png`)
300 samples, median correlation on object regions: generated vs its own source real frame 0.58, real frame vs next real frame 0.71 (3 frames later 0.44), generated vs a similar real map from another recording 0.38, two draws of one list 0.72.
Rule fixed before computing (copying if own > real-next + 0.10): **not copying**; the samples keep their source recording's look and object places, not its exact map.
