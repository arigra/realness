#!/bin/bash
#SBATCH --job-name=rd_journal_v2
#SBATCH --partition=shared_a6000
#SBATCH --qos=a6000_restricted
#SBATCH --account=research_permuter
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=1-00:00:00
#SBATCH --output=/truenas/home/arigra/jobs/logs/%x_%j.out
#SBATCH --error=/truenas/home/arigra/jobs/logs/%x_%j.err
#
# NEW script (2026-12-26), a copy of rd_journal.sh that runs scripts/rd_journal_v2.py (queue v2: supervision
# ablation, low-data seeds, resampling, 55k control). Never edit it while jobs that use it are queued or running.
# One task per job, any task of `python scripts/rd_journal_v2.py list`, e.g.
#   sbatch -J jb_abl_abl_E1_1 rd_journal_v2.sh abl abl_E1 1
# Needs the realness working tree on a branch that has scripts/rd_journal_v2.py and src/rd_ablation.py (ablation).
# Same per-task lock file as rd_journal.sh, so a task never runs twice at once under either queue.
# Real val only, never test. Resumable; skips finished work.
set -euo pipefail
if [ -z "${APPTAINER_CONTAINER:-}" ]; then
    export TASK="$*"
    source /truenas/home/arigra/jobs/lib/host.sh
    run_in_container /truenas/home/arigra/jobs/rd_journal_v2.sh          # does not return
fi
source /truenas/home/arigra/jobs/lib/env.sh
export WANDB_PROJECT=realness-rd-swap
R=/truenas/home/arigra/permuter/ariGranevich/realness
PY=/truenas/home/arigra/.venv/bin/python
cd $R
echo "python: $PY  $($PY -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))')"
echo "realness commit: $(git -C $R rev-parse --short HEAD) ($(git -C $R branch --show-current))   task: $TASK"
test -f scripts/rd_journal_v2.py || { echo "scripts/rd_journal_v2.py missing: check out the ablation branch"; exit 1; }
mkdir -p data/rd_journal/locks
exec 9> "data/rd_journal/locks/task_${TASK// /_}.lock"
flock -n 9 || { echo "another job is running $TASK; exiting"; exit 0; }
$PY scripts/rd_gate_report.py select
$PY scripts/rd_journal_v2.py task $TASK
echo "$(date +%T) done"
