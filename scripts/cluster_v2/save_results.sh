#!/bin/bash
# One-off: save the result file of a finished curve2 run (no retraining). Usage: save_results.sh curve2 a 25 1 1
# Works around rd_truth_train.py resume: the saved RNG states must be on the CPU.
set -euo pipefail
if [ -z "${APPTAINER_CONTAINER:-}" ]; then
export TASK="$*"
source /truenas/home/arigra/jobs/lib/host.sh
run_in_container /truenas/home/arigra/jobs/save_results.sh
fi
source /truenas/home/arigra/jobs/lib/env.sh
export WANDB_PROJECT=realness-rd-swap
cd /truenas/home/arigra/permuter/ariGranevich/realness
exec 9> "data/rd_journal/locks/task_${TASK// /_}.lock"
flock -n 9 || { echo "another job is running $TASK; exiting"; exit 0; }
echo "SAVE $TASK"
/truenas/home/arigra/.venv/bin/python - $TASK <<'PY'
import os, sys, torch
f, g = torch.set_rng_state, torch.cuda.set_rng_state
torch.set_rng_state = lambda s: f(s.cpu())
torch.cuda.set_rng_state = lambda s, *a: g(s.cpu(), *a)
sys.path.insert(0, os.getcwd())
import scripts.rd_journal as J
J.task(*sys.argv[1:])
PY
