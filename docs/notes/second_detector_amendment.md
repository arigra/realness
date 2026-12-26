# Amendment to journal batch 2, part C (second detector): POSTPONED (2026-12-26)

Amends `docs/notes/journal_batch2_prereg.md`, part C. Written after the audit (`audit/REPORT.md`) and the
supervision-ablation pre-registration (`docs/notes/supervision_ablation_prereg.md`, 6eabc94). No det2 run exists
(`results/rd_det2/` is absent).

## Decision

The full second-detector block is **postponed** and is not in queue v2: the ResNet-18 grid (4 runs), the real gate
(3 runs) and the 21 synthetic runs, ≈ 60 GPU-h. It is listed in `~/jobs/state/deferred.txt` (`det2_full`). The det2
tasks in `scripts/rd_journal.py` stay unchanged and are not submitted.

## Why

1. The contrasts part C was meant to test across detectors were chosen before the audit. They are:
   - real_scene_simobj → real_scene_patch_all
   - the step-6 shortcut set
   - eng_obj_ped
   - tuned vs coherent

   The audit found the first two confounded by supervision (F1.1, F2.4) and the third partly so (F6.6). Most of these
   contrasts are not established on the U-Net (F6.3; Holm over 16: only bg_patch_all → real). Replicating
   confounded or unestablished contrasts on a second architecture would not resolve them.
2. The supervision ablation (families F1, F2) decides which contrasts are about appearance and which are about
   labels. A second detector is worth its cost only for contrasts that survive that.

## What follows (not registered yet)

After the F1/F2 results, a **reduced plan** will be registered in a new file before any det2 run. Expected scope:
- the gate (grid + real seeds) unchanged
- then only the contrasts that are established, or pre-registered as primary, after F1/F2, with 3 seeds each

The decision rule will be the one in `supervision_ablation_prereg.md`: Welch 95% CIs, Holm within the family, and
recording-cluster uncertainty separately, with no fixed threshold. The rule "detector-robust if |Δ| ≥ 0.044" in
part C is withdrawn.

## Related: final test

The frozen plan `results/final_test/plan.json` (and `scripts/rd_final_test.py`, `THRESHOLD = 0.044`) still uses the
withdrawn 0.044 rule. The final test stays deferred. Before it runs, its decision rule must be re-registered: sign
agreement with val plus Welch CIs, with no fixed threshold, and the checkpoint list updated with the ablation arms.
The current files are left unchanged as the record.
