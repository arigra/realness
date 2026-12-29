#!/bin/bash
#SBATCH --job-name=rd_v3
#SBATCH --partition=shared_a6000,shared_a5000
#SBATCH --qos=a6000_restricted
#SBATCH --account=research_permuter
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=1-00:00:00
#SBATCH --output=/truenas/home/arigra/jobs/logs/%x_%j.out
#SBATCH --error=/truenas/home/arigra/jobs/logs/%x_%j.err
#
# Queue v3 (2026-12-29): runs "python <script> <args>" of the realness repo inside the usual container.
#   sbatch -J v3_grid1 rd_run_v3.sh scripts/rd_journal_v3.py task det2grid 0.001 200
# Several commands in one job: separate them with "--".  Never edit this file while jobs that use it are queued.
set -euo pipefail
if [ -z "${APPTAINER_CONTAINER:-}" ]; then
    export CMD="$*"
    source /truenas/home/arigra/jobs/lib/host.sh
    run_in_container /truenas/home/arigra/jobs/rd_run_v3.sh            # does not return
fi
source /truenas/home/arigra/jobs/lib/env.sh
export WANDB_PROJECT=realness-rd-swap
R=/truenas/home/arigra/permuter/ariGranevich/realness
PY=/truenas/home/arigra/.venv/bin/python
cd $R
echo "realness commit: $(git -C $R rev-parse --short HEAD) ($(git -C $R branch --show-current))   cmd: $CMD"
echo "$CMD" | sed 's/ -- /\n/g' | while read -r c; do
    echo "+ $c"
    $PY $c < /dev/null
done
echo "$(date +%T) done"
