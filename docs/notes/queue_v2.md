# Queue v2 (2026-12-26)

New files only; `scripts/rd_journal.py` (task numbering), `~/jobs/rd_journal.sh` and the other `~/jobs/*.sh` are
unchanged.

| File | Role |
|---|---|
| `scripts/rd_journal_v2.py` | task list (`list`), deferred/dropped list (`deferred`), dispatcher (`task`); new kind `abl`, other kinds delegated to `rd_journal.task` unchanged |
| `~/jobs/rd_journal_v2.sh` | sbatch script (copy of rd_journal.sh; same per-task lock file, so one task never runs twice at once under either queue) |
| `~/jobs/submit_v2.sh` | idempotent submitter (login shell); `DRY_RUN=1` to preview |
| `~/jobs/state/v2_submitted.tsv`, `~/jobs/state/deferred.txt` | written by the submitter |

Reference copies of the two `~/jobs` files (not a git repo) are in `scripts/cluster_v2/`
(md5 rd_journal_v2.sh 71cb2c7ea6a08b6bb499a89d4d31476e, submit_v2.sh 2db76a6fd83f7b19c22e967410fcc6ce).

**The realness working tree must stay on a branch that contains `scripts/rd_journal_v2.py` and `src/rd_ablation.py`**
(branch `ablation`, or after merging it): jobs run the code in the working tree, and `rd_journal_v2.sh` exits if
the file is missing.

## Order (78 tasks; done, live and active ones are skipped)

1. abl_E1 s1–3, abl_E2 s1–3
2. real_scene_patch s2–3 (`truth step6`)
3. abl_patch_simboxes s1–3
4. real_bg_simobj s3 if missing (its val JSON exists, so it is skipped; s2 = held job 30917, never touched or used as a dependency)
5. low-data curve a, b, c × N 25/50/100/250 × s1–3 (s1 everywhere and b n25 s2–3 done; a n25/50 s2–3 = queued curve_a jobs; c seeds 2–3 include their own 50k pretrain)
6. real-subset resampling (`curve2`: a, b × N 25/50 × draws 1, 2 × s1–3)
7. compute-matched 55k-step control (`a55k`: N 25/50 × s1–3)

Deferred (in `deferred.txt`, never submitted): the 11 swap seeds (cancelled 21:28, `state/deferred_cancelled.log`),
eng_obj_car s2, arms d/e, E3, the uninformative-pretraining control, fixed-N DiT, the full second detector, the final
test. **Dropped:** recipe stage 2 (R1/R2 seeds 2–3).

## Checks run in this session (no Slurm here; simulated squeue, fake sbatch)

- Dry run with the queue as of 21:40 (held 30917, curve_a ×4 pending, swap_scenes s3 running): 12 submissions to
  reach the cap of 20, E1 s1 first, each lane chained `afterany` behind the newest live non-held jobs (never 30917);
  curve_a tasks reported LIVE, finished runs DONE.
- Re-run right after: 0 new submissions (room 0).
- A v2 job that leaves the queue without a result is reported (`V2-SUB … check its log`) and not resubmitted.
- Cost: ≈ 64 GPU-h (`docs/notes/lowdata_gpu_cost.md`).
