# Scene-recipe test at N=25 — pre-registration (2026-12-23, before any number)

> **Amendment 2026-12-26 (after the audit, `audit/REPORT.md` F6.1–F6.3):** the fixed 0.044 rule is **withdrawn** as a decision rule. Contrasts are judged by Welch 95% CIs with Holm correction within pre-registered families (every member counted; untestable members p = 1; `audit/scripts/a8b_stats_holm16.py`), with recording-cluster uncertainty reported separately. The pre-registered 0.042 band is quoted only as what was registered. Seed SD is detector-training noise only (one dataset draw per set). The rule text below is kept unchanged as the record of what was registered.

**Question.** Does the coherent simulator's *scene recipe* (what objects, where, how fast) matter for a real-25
detector, with the renderer unchanged? Go/no-go for learning the scene distribution (Idea 1, paused).

**Arms** (code: scripts/rd_recipe.py; src/coherent_sim.py unchanged, used through src/rd_synth.py's CoherentBoxes).
Each recipe set = 1,002 × 12-frame train sequences (8,016 samples) + 100 val sequences, seeds SEED0 + i, boxes and
input normalisation exactly as the coherent set (src/rd_synth.build). Only the object sampler differs:
- **b** coherent default recipe (existing set and pretrained detectors, seeds 1–3).
- **R1 fit**: per-class KDEs of range and radial speed, class mix and objects per sample, fitted to the 100
  distinct real-25 train samples (56 objects: 8 ped, 8 cyc, 40 car; 48/48/4 % with 0/1/2 objects). Every object is
  a fresh draw (range and v_r from the KDE; speed from the class default interval, raised to |v_r|; heading set so
  the radial speed at t = 0 is v_r); azimuth U(−60°, 60°) and RCS default. Not copied scene by scene.
- **R2 wide**: initial range U(1, 50) m; each class's speed interval widened 1.5× about its centre (floor 0.1 m/s).
- **R3 close-slow cars**: each car with probability 0.5 at initial range U(3, 15) m and speed U(1, 5) m/s; else default.
- **R4 weak classes**: class mix 40 % pedestrian / 40 % cyclist / 20 % car.

**Protocol.** Each arm: synthetic-only truth run (50,000 steps, gate recipe), then real-25 fine-tune for 5,000 steps
exactly as arm b (scripts/rd_gencurve_ft.py recipe). Seed s = pretrain seed s + fine-tune seed s. Real val only,
never test. Primary score = class-mean centre AP over radii 1/2/4 (real val, final checkpoint).

**Order.** Stage 1: seed 1 of R1–R4, and seeds 2–3 of arm b (fine-tunes from coherent seeds 2–3). Stage 2: seeds 2–3
of the best one or two recipes by seed-1 fine-tuned score.

**Pass rule.** A recipe passes if its 3-seed mean fine-tuned score beats b's 3-seed mean by ≥ 0.044 (the smallest
trustworthy difference between 3-seed means). Seed-1 numbers only choose stage 2; they decide nothing.
Synthetic-only scores are reported, not tested.

**Caveat.** Real-25 holds one pedestrian and one cyclist track (8 objects each), so R1's ped/cyc distributions are
narrow by construction.

## Stage 1 result (2026-12-24; real val, final checkpoint; `python3 scripts/rd_recipe.py report` → `results/rd_recipe/report.json`)
| arm | seed(s) | synthetic only | + real-25 fine-tune |
|---|---|---|---|
| b | 1 / 2 / 3 | 0.1785 / 0.1413 / 0.1753 | 0.2055 / 0.2121 / 0.2142 (mean **0.2106**) |
| R1 fit | 1 | 0.1890 | **0.2259** |
| R2 wide | 1 | 0.1813 | 0.1965 |
| R3 close-slow cars | 1 | 0.1532 | 0.1877 |
| R4 weak classes | 1 | 0.1390 | 0.1844 |

No verdict yet (the rule needs 3-seed means). By seed 1, stage 2 = R1 (+0.015 over b's mean) and R2. b's fine-tuned seeds agree within 0.009.
