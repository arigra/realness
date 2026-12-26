# Journal batch 2: pre-registration (2026-12-26)

> **Amendment 2026-12-26 (after the audit, `audit/REPORT.md` F6.1–F6.3):** the fixed 0.044 rule is **withdrawn** as a decision rule. Contrasts are judged by Welch 95% CIs with Holm correction within pre-registered families (every member counted; untestable members p = 1; `audit/scripts/a8b_stats_holm16.py`), with recording-cluster uncertainty reported separately. The pre-registered 0.042 band is quoted only as what was registered. Seed SD is detector-training noise only (one dataset draw per set). The rule text below is kept unchanged as the record of what was registered.

Written and committed BEFORE any run of this batch (decided by the reviewer checklist on the 24 Dec draft). Scope:
CARRADA only; claims restricted to the position-conditioned DiT tested; no new metric, simulator or generator.
Protocol T unchanged (results/rd_gate/selected.json; primary = class-mean centre AP over radii 1/2/4 on real CARRADA
val); fine-tunes are scripts/rd_gencurve_ft.py's (real-N, 5,000 steps). Test only in part E, once.

Code: scripts/rd_journal.py (new task kinds `curve2`, `det2grid`, `det2`, `a55k`, and `truth step6`; the batch-1 tasks
and their code are unchanged), scripts/rd_final_test.py (part E). The new tasks are appended to the queue after the
batch-1 tasks; the recipe stage 2 stays last. Submission: ~/jobs/submit_journal_resume.sh (unchanged; it reads the
queue and never submits a task twice).

Rules (docs/notes/uncertainty.md): the pre-registered 0.042 band (single run vs a 3-seed mean) and the later pooled
rule 0.044 (two 3-seed means) are reported separately; contrasts below use 0.044 for 3-vs-3 means. Welch 95% CIs are
reported, not gated. Pooled seed SD with all runs to date: 0.0195 (29 df).

## Priority and cost (A6000, ~2.2 GPU-h per 50k-step truth run, ~0.3 h per 5k-step fine-tune)

| Part | Tasks | GPU-h |
|---|---|---|
| A real-subset resampling | 24 fine-tunes | ~7 |
| B step 6 seeds 2–3 | 2 | ~4.4 |
| C second detector (4 grid + 3 real + 21 synthetic) | 28 | ~60 (assumes ResNet-18 ≤ U-Net cost) |
| D compute-matched real-only control | 6 × 55k steps | ~14.5 |
| E frozen final test | inference, once | ~0.5 |
| **total** | 60 tasks + E | **~86** |

## (A) Real-subset resampling (arms a and b)

Two new subset draws per N ∈ {25, 50}: radSeq's own method (scripts/make_radial_subset.py: `sorted(default_rng(k)
.permutation(1005)[:N])`, k = 1, 2; k = 0 reproduces the original subsets exactly, checked 2026-12-26). Nested
(25 ⊂ 50) within a draw; draw 1 and 2 share 3 and 5 of their 50 windows with draw 0. Arms a (real-N only) and b
(coherent seed-s detector → real-N), 3 seeds each, the **same subset and seed for a and b** (paired). Sets
real_n<N>_d<k>, run names ft_{a,b}_n<N>_d<k>_unet_lr0.001_e20_s<s>.

**Arm c is not rerun**: its generator (gen_n<N>) was fine-tuned on the original subset (draw 0) only; resampling c
would need a new generator per draw, which is out of scope (no new generator).

Expected: b − a > 0 on every draw at N = 25 and 50 (draw 0: b 0.211 3-seed vs a 0.170 seed 1 at N = 25; b 0.265 vs a
0.182 at N = 50, seed 1).
Decision: "coherent pretraining helps at N" holds if the paired mean of b − a over the 9 (draw, seed) pairs
(draws 0–2 × seeds 1–3) is ≥ 0.044 and b − a > 0 in at least 2 of the 3 draws (draw means); "subset-dependent" if the
draws disagree in sign; "not resolved" otherwise.

## (B) Step 6 real_scene_patch, seeds 2–3

The partial-source mix (real car and cyclist patches, coherent pedestrians) has one seed: 0.165 (pedestrian 0.157,
cyclist 0.163, car 0.175). Expected: the 3-seed mean stays within 0.044 of 0.165, and the shortcut pattern holds:
pedestrian AP below coherent's 3-seed pedestrian AP (0.366) by > 0.1 in every seed, cyclist and car above coherent's.
If the pedestrian drop is < 0.1 in any seed, Figure 5's "shortcut" reading is reported as seed-dependent.

## (C) Second detector

**Architecture: CenterNet with a ResNet-18 encoder and a top-down (FPN-style) decoder to stride 2**
(src/rd_detector.py ResNet18Backbone; it was the gate's pre-registered fallback (a), never trained because the U-Net
passed). Different from the U-Net in encoder family (residual, BatchNorm, 7×7 stride-2 stem, 4 down-sampling stages to
1/32 vs the U-Net's GroupNorm conv blocks), feature fusion (additive top-down vs concatenating skips), output
resolution (stride 2 vs 1) and size (11.5 M vs 3.5 M parameters). Same 5-frame input, heads, loss, decode, Doppler
flip, metric, split and scene lists.

Recipe, frozen on a real-trained val gate before any synthetic source (as rd_gate_prereg.md):
1. Grid on real CARRADA train, seed 0: lr {3e-4, 1e-3} × epochs {100, 200}; select max val primary (ties: lower lr,
   fewer epochs) → results/rd_det2/selected.json, written once.
2. Gate: seeds 1 and 2 of the selected recipe, each ≥ 0.90 × TMVA-Net's val primary (bar 0.4016, results/rd_gate/
   gate.json); if they split, seed 3 and 2 of 3 must pass → results/rd_det2/gate.json.
3. **If the gate fails, no synthetic run is made** (the tasks exit without training) and the paper keeps the
   single-detector caveat.
4. Then, 3 seeds each: real; coherent, tuned, eng_obj_ped; real_scene_simobj, real_scene_patch_all; real_scene_patch,
   gen_real_scenes.

Expected (U-Net 3-seed values in brackets): gate passes, though stride 2 may cost centre AP at radius 1;
tuned < coherent [−0.045]; real_scene_simobj > coherent [+0.063]; real_scene_patch_all > real_scene_simobj [+0.099];
eng_obj_ped < coherent [−0.101]; gen_real_scenes > coherent [+0.057].
Decision per contrast: "detector-robust" if the ResNet-18 difference has the U-Net's sign and |Δ| ≥ 0.044;
"same sign, not resolved" if the sign agrees but |Δ| < 0.044; "detector-dependent" if the sign flips.

## (D) Compute-matched real-only control

Arm a at N = 25 and 50 trained for 55,000 steps (220 epochs of the 8,016-sample repeated set; same cosine schedule,
lr 1e-3, 5% warmup) = arm b's total (50,000 pretrain + 5,000 fine-tune), 3 seeds; run names
ft_a55k_n<N>_unet_lr0.001_e220_s<s>.
Expected: a55k ≤ arm a + 0.044 (longer training on 100–200 distinct samples overfits), and b − a55k ≥ 0.044.
Decision: if b − a55k < 0.044 (3-seed means), b's advantage over a is attributed to compute, not to the synthetic
data, and the paper says so.

## (E) Frozen final test

Plan frozen in results/final_test/plan.json (written by `scripts/rd_final_test.py plan`, committed with this file):
186 checkpoints = every final.pt of seeds 1–3 of: real (U-Net gate recipe), coherent, tuned, spec, blobs,
gen_real_scenes, eng_objects, eng_obj_{ped,cyc,car}, the six swaps, real_scene_patch, real_scene_simobj,
real_scene_patch_all, real_bg_simobj, real_bg_patch_all, real_patch_shuffled; curve arms a, b, c at N = 25/50/100/250,
d at 50/100, e at 25/100; a and b on draws 1–2 at N = 25/50; a55k at N = 25/50; recipe fine-tunes R1, R2; and, if its
gate passes, the second detector's 8 sources. 28 primary contrasts (listed in plan.json with their val sign).
Threshold: a contrast is **confirmed on test** if sign(B − A) equals its val sign AND |B − A| ≥ 0.044 (3-seed
means; pooled-draw contrasts use 9 runs per side). Welch 95% CIs reported, not gated. Test scores are expected to be
lower than val across the board (gate: 0.372/0.377 test vs 0.456/0.475 val), so only differences are compared.
Scored ONCE (`score --i-have-checked-all-seeds-are-done`), refused while any planned checkpoint is missing or the
second detector's gate is undecided; a DONE marker blocks a second scoring.
**Earlier test use (disclosed):** the gate scored test once on 2026-12-02 (U-Net seeds 1–2: 0.3716 / 0.3768;
TMVA-Net 0.3286; commit 205bc10), as rd_gate_prereg.md prescribed. Nothing else has touched test.
