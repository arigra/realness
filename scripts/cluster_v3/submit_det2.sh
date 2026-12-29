#!/bin/bash
# Submits the reduced second-detector plan (docs/notes/second_detector_reduced_prereg.md) as 17 chained jobs.
#   DRY_RUN=1 bash submit_det2.sh   prints the jobs only.   TIER2=1 adds the 55,000-step control.
# Order: grid -> real seeds 1-3 (gate) -> synthetic sources -> N = 25 fine-tunes. Two jobs run at a time (QOS limit).
set -euo pipefail
cd /truenas/home/arigra/jobs
T="scripts/rd_journal_v3.py task"
N=0
S() {   # S <job name> <dependency or -> <commands>
    local dep=(); [ "$2" != - ] && dep=(--dependency="afterok:$2" --kill-on-invalid-dep=yes)
    N=$((N + 1))
    if [ -n "${DRY_RUN:-}" ]; then echo "$1 after [$2]: ${*:3}" >&2; echo "$1"; return; fi
    sbatch --parsable -J "$1" "${dep[@]}" rd_run_v3.sh "${@:3}" 2>/dev/null
}
g1=$(S d2_grid1 - $T det2grid 0.001 200 -- $T det2grid 0.0003 100)
g2=$(S d2_grid2 - $T det2grid 0.0003 200 -- $T det2grid 0.001 100)
r=()
for k in 1 2 3; do r+=("$(S d2_real_$k "$g1:$g2" $T det2real $k)"); done
R="${r[0]}:${r[1]}:${r[2]}"
c=()
for k in 1 2 3; do c+=("$(S d2_coh_$k "$R" $T det2 synth coherent $k)"); done
for k in 1 2 3; do S d2_tuned_$k "$R" $T det2 synth tuned $k > /dev/null; done
for k in 1 2 3; do S d2_fid_$k "$R" $T det2 engine2 eng_obj_ped $k -- $T det2 step7 real_scene_simobj $k > /dev/null; done
for k in 1 2 3; do
    cmds=(); for d in 0 1 2; do for a in a b; do cmds+=(-- $T det2ft $a $d $k); done; done
    [ -n "${TIER2:-}" ] && cmds+=(-- $T det2ft a55k 0 $k)
    S d2_low_$k "${c[$((k - 1))]}" "${cmds[@]:1}" > /dev/null
done
squeue -u arigra -o '%i %j %T %E' 2>/dev/null || true
