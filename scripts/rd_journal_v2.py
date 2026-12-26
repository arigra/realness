"""Queue v2 (after the audit; docs/notes/supervision_ablation_prereg.md, docs/notes/lowdata_gpu_cost.md). NEW file:
scripts/rd_journal.py and its task numbering are unchanged (queued jobs depend on them). Task kinds that already
exist there are delegated to rd_journal.task unchanged; the one new kind is

    task abl <abl_E1|abl_E2|abl_patch_simboxes> <seed>   # supervision ablation truth run (scripts/rd_ablation_train.py)

    python scripts/rd_journal_v2.py task abl abl_E1 1
    python scripts/rd_journal_v2.py list        # the v2 queue, in priority order
    python scripts/rd_journal_v2.py deferred    # deferred / dropped tasks (not queued)

queue(), deferred() and run_name() are self-contained (no imports), so ~/jobs/submit_v2.sh can read them on the login
shell without torch. Real val only; the test split is never loaded.
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def queue():
    """Priority order (PI plan, 2026-12-26). Done / running / queued tasks are skipped by the submitter."""
    q = [("abl", "abl_E1", k) for k in (1, 2, 3)]
    q += [("abl", "abl_E2", k) for k in (1, 2, 3)]
    q += [("truth", "step6", "real_scene_patch", k) for k in (2, 3)]
    q += [("abl", "abl_patch_simboxes", k) for k in (1, 2, 3)]
    q += [("truth", "step8", "real_bg_simobj", 3)]                 # only if missing (its val JSON exists: skipped)
    q += [("curve", arm, n, k) for arm in ("a", "b", "c") for n in (25, 50, 100, 250) for k in (1, 2, 3)]
    q += [("curve2", arm, n, draw, k) for draw in (1, 2) for n in (25, 50) for k in (1, 2, 3) for arm in ("a", "b")]
    q += [("a55k", n, k) for n in (25, 50) for k in (1, 2, 3)]
    return q


def deferred():
    """Not queued. Written to ~/jobs/state/deferred.txt by submit_v2.sh."""
    d = [(("truth", "swap", f"swap_{s}", k), "deferred: swap seeds (11; swap_scenes s3 was already running)")
         for s in ("scenes", "strength", "background", "snr", "windows", "labels") for k in (2, 3)
         if (s, k) != ("scenes", 3)]
    d += [(("truth", "engine2", "eng_obj_car", 2), "deferred: eng_obj_car s2 (failed requeue)")]
    d += [(("curve", "d", n, k), "deferred: arm d") for n in (50, 100) for k in (2, 3)]
    d += [(("curve", "e", n, k), "deferred: arm e") for n in (25, 100) for k in (2, 3)]
    d += [(("E3",), "deferred: E3 shuffled patches with fixed supervision (not built)"),
          (("uninformative_control",), "deferred: uninformative-pretraining control for arm b (not built)"),
          (("fixed_N_DiT",), "deferred: fixed-N DiT draws (FID at constant N; needs generation)"),
          (("det2_full",), "deferred: full second detector (det2grid x4, det2 real x3, det2 synthetic x21); "
                           "a reduced plan follows after the F1/F2 results"),
          (("final_test",), "deferred: frozen final test (scripts/rd_final_test.py), once, at the end")]
    d += [(("recipe", r, k), "DROPPED: recipe stage 2") for r in ("R1", "R2") for k in (2, 3)]
    return d


def run_name(t):
    """The run name whose results/*/val/<name>.json marks the task done."""
    k = t[0]
    if k == "abl":
        return f"{t[1]}_unet_lr0.001_e200_s{t[2]}"
    if k == "truth":
        return f"unet_lr0.001_e200_s{t[3]}" if t[1] == "real" else f"{t[2]}_unet_lr0.001_e200_s{t[3]}"
    if k == "curve":
        return f"ft_{t[1]}_n{t[2]}_unet_lr0.001_e20_s{t[3]}"
    if k == "curve2":
        return f"ft_{t[1]}_n{t[2]}_d{t[3]}_unet_lr0.001_e20_s{t[4]}"
    if k == "a55k":
        return f"ft_a55k_n{t[1]}_unet_lr0.001_e220_s{t[2]}"
    return None


def task(kind, *a):
    if kind == "abl":
        cmd = [sys.executable, "scripts/rd_ablation_train.py", "--source", a[0], "--seed", str(a[1])]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=REPO, check=True)
    else:
        sys.path.insert(0, str(REPO))
        import scripts.rd_journal as J                     # unchanged batch-1/2 task code
        J.task(kind, *a)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for t in queue():
            print(" ".join(map(str, t)))
    elif sys.argv[1] == "deferred":
        for t, why in deferred():
            print(" ".join(map(str, t)) + "\t" + why)
    elif sys.argv[1] == "task":
        task(*sys.argv[2:])
