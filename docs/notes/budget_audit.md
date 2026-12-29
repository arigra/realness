# Real-data budget audit (2026-12-26)

Question: for each arm and truth set, which real CARRADA data did it touch, and does any arm use more than its stated
budget (N real sequences for the low-data arms; the real TRAIN split for the truth sets)? Real val is the evaluation
split, so any use of it is listed too. Test: scored once, for the gate only (see the end).

Definitions. CARRADA train = 18 recordings. A "sequence" in the low-data arms is an **8-frame window**, not a recording:
radSeq `data/carrada_seq_n<N>` = the first N of one fixed permutation (seed 0) of the 1,005 train windows (nested,
25 ⊂ 50 ⊂ 100 ⊂ 250). The N windows span many recordings:

| N | windows | recordings | frames |
|---|---|---|---|
| 25 | 25 | 13 of 18 | 200 |
| 50 | 50 | 15 | 400 |
| 100 | 100 | 17 | 800 |
| 250 | 250 | 18 | 2,000 |

So "N = 25" means 25 short clips drawn from 13 recordings, not 25 recordings. The paper must say so; budgets in
recordings would be much smaller.

## Shared by every arm (including real-only)

| Item | Source | Budget status |
|---|---|---|
| Detector input scaling | MVRSS `rd_stats_all.json` min/max (37.60, 119.08 dB), MVRSS's "tvt" statistics = train + val + test | 2 scalars from all splits; standard MVRSS practice, identical for all arms, so it cannot favour any arm. Disclose. |
| Detector recipe (U-Net, lr 1e-3, 200 epochs) | Gate grid: 4 real-train runs, chosen on **real val** (rd_gate_prereg.md) | Val access at the recipe level, shared by all arms. Disclose. |
| Fine-tune length (5,000 steps) | Fixed in rd_gencurve_prereg.md as 10% of the truth length, citing the gate runs' val curve (0.47 at 5,000 steps) | Mild val information, shared by arms a–e and recipes. Disclose. |
| Real-val monitoring | Every run logs real val every 10% | Curves only; the final checkpoint is always the result (no early stopping or selection). OK. |

## Low-data arms (budget: the N windows)

| Arm | Labels / object lists | Real maps or patches | Input mean/std | Generator training and snapshot choice | Val access | Verdict |
|---|---|---|---|---|---|---|
| a real-N | N windows' CARRADA boxes | N windows (4 samples each, t = 4..7) | none beyond the shared scaling | – | monitoring only | **within budget** |
| b coherent → real-N | coherent pretrain: none (spec simulator, default CalibrationProfile, own scene sampler) | fine-tune: N windows | synthetic set mapped to the **full real-train** mean/std (2 scalars) | – | monitoring only | **minor leak** (2 scalars, see below) |
| c DiT(N) → real-N | DiT conditioned on the N windows' tracks | DiT fine-tuned on the N windows' maps (radSeq subset stats.pt from the N windows); pretrained on simulator maps only (`carrada_pre_p16`) | DiT set mapped to the full real-train mean/std | **Snapshot chosen by radSeq's realism sweep on real VAL half A, gated on val half B** | **yes: generator selection used real val maps** | **breaks val-blindness** (not the N budget) |
| d DiT(N) on coherent scenes → real-N | coherent scenes (no real labels) | same DiT and snapshot as c | full real-train mean/std | same as c | **yes (same snapshot)** | **breaks val-blindness** |
| e transplant(N) → real-N | situations resampled from the N windows' labels | the N windows' own object tracks, moved onto coherent backgrounds; floors from those tracks | full real-train mean/std | – | monitoring only | **minor leak** (2 scalars) |
| R1 fit → real-25 | scene sampler fitted to real_n25's 100 distinct samples | fine-tune: N windows | full real-train mean/std | – | monitoring only | minor leak (2 scalars) |
| R2–R4 | hand-set changes of coherent's sampler | fine-tune: N windows | full real-train mean/std | – | monitoring only | minor leak (2 scalars) |

**Size of the 2-scalar leak.** The real_nN frames' own mean/std vs the full-train values used (0.25713 / 0.04539):
N = 25: +0.024 SD in mean, SD ratio 1.016; N = 50: +0.023, 1.004; N = 100: +0.003, 0.977; N = 250: +0.003, 0.986.
A shift of ≤ 0.024 SD and ≤ 2.3% in scale before a 5,000-step real-N fine-tune is negligible; no rerun needed for it.

**Val-informed generator snapshot (c, d).** The generator snapshot was chosen with real val maps (realism, not
detection), and the detector is scored on the same val split. This can only help c and d. Consequences:
- "c does not beat a" (c < a at every N, seed 1) is conservative: a val-blind choice could not do better on average.
- **d at N = 50 (0.230 vs a 0.182, seed 1)** and any claim that d helps are NOT val-blind. Before that claim is made,
  either (i) report it as exploratory, or (ii) strict rerun: choose the snapshot on the N train windows only (or take
  the last snapshot), regenerate gen_simscenes_n50/100 and gen_n*, and retrain c/d. Cost ≈ 4 generations (≈ 1 GPU-h
  each) + 8 pretrains × 3 seeds (≈ 53 GPU-h). Recommended only if the paper keeps a positive claim for d.

## Truth sets and the gap ladder (budget: the real TRAIN split)

| Set | Real data used | Val access | Verdict |
|---|---|---|---|
| coherent, spec, blobs | coherent/spec: none (specs); blobs: real train boxes (its own definition) | – | within (train) |
| tuned (and rev_*, built from it) | fixes fitted on radSeq carrada_seq_n50 (50 train windows; results/tuning/carrada.json) | **yes: which fixes to keep was chosen by AP@2 on the whole real val split** (`scripts/choose_best.py`, `docs/notes/2026-11-02-simulators.md`) | val-informed simulator choice; disclose (corrected 2026-12-29: this row said "–") |
| swap_* (scenes, strength, background, snr, windows, labels), eng_* | real-train-fitted pieces from results/tuning/carrada.json (n50 windows) | – | within (train) |
| step 5 (car/cyc_fixed, real_car/cyc_patch) | footprint calibration (rd_step5/calibration.json) and patches: real train | – | within (train) |
| step 6 real_scene_patch, step 7 real_scene_simobj / patch_all | scene table = real train labels; patches = real train windows | – | within (train) |
| step 8 real_bg_simobj, real_bg_patch_all | backgrounds = object-free 12-frame real train windows; patches = real train | – | within (train) |
| real_patch_shuffled | as patch_all, patches permuted within class | – | within (train) |
| gen_real_scenes | DiT fine-tuned on the full real train (carrada_ft_p16); snapshot chosen by radSeq's realism study on real val | **yes (snapshot)** | val-informed generator choice; disclose |
| real (gate recipe) | full real train | recipe chosen on val (shared) | – |

All synthetic truth sets are mapped to the full real-train input mean/std; that is inside their budget (train).

## Test split

The gate's test was scored once (results/rd_gate/test: TMVA-Net and U-Net seeds 1–2), as rd_gate_prereg.md prescribed.
No synthetic or low-data run has touched test. The frozen final test (journal_batch2_prereg.md, part E) must disclose
this earlier use.

## Verdict

- **No arm uses more real TRAIN data than its budget**, apart from 2 input-scaling scalars (≤ 0.024 SD effect):
  no strict rerun needed for the N budget.
- **Val-blindness is broken for the generator arms c and d** (and gen_real_scenes) through snapshot selection on real
  val. Claims that rest on c/d being good need a strict rerun or an "exploratory" label; claims that c/d do not
  help are conservative and stand.
- Shared val/test touches (recipe grid, fine-tune length, MVRSS tvt scaling, the gate's one test pass) apply to every
  arm equally and are disclosed, not rerun.
- Wording: "N sequences" must be read as N 8-frame windows (13–18 recordings); state it in every figure and table.

## Correction, 2026-12-29

- **tuned used real val.** Its set of fixes was the one with the highest mean AP@2 on real val (`results/tuning/best.json`),
  with the earlier detector and metric. The choice can only favour tuned on val. "tuned trains worse than coherent" is
  therefore not explained by it, but the paper must disclose it, and tuned may not be described as val-blind.
- **From now on** no simulator, generator or snapshot is chosen on real val or test. Choices use splits by recording
  inside the N permitted clips.
- **What the N = 25 clips contain** (100 scored frames, 4 per clip): clip choice 0: 8 pedestrian, 8 cyclist and 40 car
  labels from 13 recordings; choice 1: 36 / 32 / 43 from 12; choice 2: 16 / 27 / 20 from 11.
