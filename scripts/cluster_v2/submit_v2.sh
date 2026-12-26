#!/bin/bash
# Queue v2 submitter (NEW file, 2026-12-26). Submits the tasks of realness scripts/rd_journal_v2.py `queue()` in
# priority order with ~/jobs/rd_journal_v2.sh. Idempotent: safe to run again at any time (login shell).
#
# A task is skipped when ANY of these holds (checked on every run):
#   DONE      its result JSON exists (results/*/val/<run name>.json)
#   LIVE      a job with its name (jb_<task>, the batch-1/2 naming, so both queues see each other) is in squeue in
#             any state: pending, running, or held (e.g. held job 30917 = real_bg_simobj s2; the queued curve_a jobs)
#   ACTIVE    a run directory data/*/runs/<run name>/ has a resume.pt or checkpoint written in the last 45 minutes
#   V2-SUB    this script already submitted it (state/v2_submitted.tsv) and it is no longer live and has no result:
#             reported, NOT resubmitted (set RESUBMIT_FAILED=1 to resubmit those)
# Tasks only in the batch-1/2 state file (state/journal_submitted.tsv) that are neither live nor done (e.g. cancelled)
# ARE submitted by v2. If squeue cannot be read, nothing is submitted.
#
# Job cap: MAXJOBS (default 20) minus all your jobs in squeue (any state). Lanes: LANES (default 2); each new job
# waits (afterany) for its lane's tail = this script's last live job in that lane, else one of your newest live,
# non-held jobs, so at most LANES v2 chains run at once. Held jobs (and job 30917) are never used as a dependency.
# Deferred and dropped tasks: written to state/deferred.txt on every run; never submitted.
# Testing without Slurm: SQUEUE_FILE (lines "jobid|name|state|reason"), STATE_FILE, DRY_RUN=1.
#
#   bash ~/jobs/submit_v2.sh            (login shell)
#   DRY_RUN=1 bash ~/jobs/submit_v2.sh  (print what would be submitted)
set -euo pipefail
cd /truenas/home/arigra/jobs
mkdir -p state
exec 7> state/v2_submit.lock
flock -n 7 || { echo "another submit_v2.sh is running; exiting"; exit 0; }
exec python3 - <<'PY'
import ast, os, re, subprocess, sys, time
from pathlib import Path

R = Path("/truenas/home/arigra/permuter/ariGranevich/realness")
J = Path("/truenas/home/arigra/jobs")
STATE = Path(os.environ.get("STATE_FILE", J / "state/v2_submitted.tsv"))
DEFERRED = J / "state/deferred.txt"
MAXJOBS, LANES = int(os.environ.get("MAXJOBS", "20")), int(os.environ.get("LANES", "2"))
PROTECT = {"30917"}                                             # held real_bg_simobj s2: never touched or chained on
DRY, RESUB = os.environ.get("DRY_RUN") == "1", os.environ.get("RESUBMIT_FAILED") == "1"

src_p = R / "scripts/rd_journal_v2.py"
if not src_p.exists():
    sys.exit(f"{src_p} missing: check out the realness 'ablation' branch first")
ns = {}
exec(compile(ast.Module([n for n in ast.parse(src_p.read_text()).body if isinstance(n, ast.FunctionDef)
                         and n.name in ("queue", "deferred", "run_name")], []), "q", "exec"), ns)
tasks = [[str(x) for x in t] for t in ns["queue"]()]
name = lambda t: "jb_" + "_".join(t)[:40]                      # = submit_journal.sh's naming
assert len({name(t) for t in tasks}) == len(tasks), "job names collide"

with DEFERRED.open("w") as f:
    f.write(f"# written by submit_v2.sh {time.strftime('%F %T')}; never submitted by v2\n")
    for t, why in ns["deferred"]():
        f.write(" ".join(map(str, t)) + "\t" + why + "\n")


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return subprocess.CompletedProcess(cmd, 1, "", str(e))


user = os.environ.get("USER", "")
if os.environ.get("SQUEUE_FILE"):
    text = Path(os.environ["SQUEUE_FILE"]).read_text()
else:
    r = run(["squeue", "-u", user, "-h", "-o", "%i|%j|%T|%r"])
    if r.returncode:
        sys.exit(f"squeue failed ({r.stderr.strip()[:200]}): refusing to submit anything")
    text = r.stdout
live = []
for line in text.splitlines():
    p = line.strip().split("|")
    if len(p) >= 3 and p[0]:
        live.append((p[0], p[1], p[2], p[3] if len(p) > 3 else ""))
live_by = {nm: (jid, st, rs) for jid, nm, st, rs in live}
live_ids = {jid for jid, _, _, _ in live}
held = {jid for jid, _, st, rs in live if "held" in rs.lower() or "held" in st.lower()} | PROTECT

state = {}
if STATE.exists():
    for line in STATE.read_text().splitlines():
        p = line.split("\t")
        if len(p) >= 4:
            state[p[2]] = (p[1], int(p[3]))


def done(t):
    return any(R.glob(f"results/*/val/{ns['run_name'](t)}.json"))


def active(t):
    now = time.time()
    for d in R.glob(f"data/*/runs/{ns['run_name'](t)}"):
        for f in list(d.glob("resume.pt")) + list(d.glob("ckpt_*.pt")):
            if now - f.stat().st_mtime < 45 * 60:
                return True
    return False


status = {}
for i, t in enumerate(tasks):
    nm = name(t)
    if done(t):
        status[i] = "DONE"
    elif nm in live_by:
        status[i] = f"LIVE {live_by[nm][0]} {live_by[nm][1]} {live_by[nm][2]}".strip()
    elif active(t):
        status[i] = "ACTIVE (run files written < 45 min ago)"
    elif nm in state and not RESUB:
        status[i] = f"V2-SUB {state[nm][0]}: not live, no result -> check its log (not resubmitted)"

# lane tails
tails, used = {}, set()
for lane in range(LANES):
    mine = [jid for nm, (jid, ln) in state.items() if ln == lane and jid in live_ids and jid not in held]
    if mine:
        tails[lane] = max(mine, key=int)
        used.add(tails[lane])
others = sorted((jid for jid in live_ids if jid not in held and jid not in used and jid.isdigit()), key=int, reverse=True)
for lane in range(LANES):
    if lane not in tails and others:
        tails[lane] = others.pop(0)

room = max(0, MAXJOBS - len(live))
print(f"jobs in squeue: {len(live)} (held/protected: {sorted(held)}); cap {MAXJOBS}; room now: {room}; "
      f"lane tails: {tails}")
submitted, lane_next = [], 0
for i, t in enumerate(tasks):
    if i in status:
        continue
    if len(submitted) >= room:
        break
    lane = lane_next % LANES
    lane_next += 1
    dep = tails.get(lane)
    cmd = ["sbatch", "--parsable", "-J", name(t)] + ([f"--dependency=afterany:{dep}"] if dep else []) + \
          ["rd_journal_v2.sh", *t]
    if DRY:
        jid = f"dry{i}"
        print("DRY", " ".join(cmd))
    else:
        r = run(cmd)
        if r.returncode:
            if re.search(r"MaxSubmit|AssocMaxSubmit|QOSMaxSubmit", r.stderr + r.stdout):
                print(f"submit limit reached at task {i} ({' '.join(t)}): stopping cleanly")
                break
            sys.exit(f"sbatch failed for task {i} ({' '.join(t)}): {r.stderr.strip()}")
        jid = r.stdout.strip().split(";")[0]
        with STATE.open("a") as f:                              # written at once: a rerun never resubmits it
            f.write(f"{i}\t{jid}\t{name(t)}\t{lane}\t{' '.join(t)}\n")
    tails[lane] = jid
    status[i] = "SUBMITTED"
    submitted.append(i)
    print(f"lane {lane}  {jid}  afterany:{dep or '-'}  task {i}: {' '.join(t)}")

print("\nstatus:")
for i, t in enumerate(tasks):
    print(f"  {i:3d} {' '.join(t):32s} {status.get(i, 'TODO (not submitted yet: no room)')}")
left = [i for i in range(len(tasks)) if i not in status]
print(f"\nsubmitted now: {len(submitted)}; still to submit: {len(left)} of {len(tasks)}"
      + ("; run this script again when jobs finish" if left else ""))
print(f"deferred/dropped (not submitted): {DEFERRED}")
PY
