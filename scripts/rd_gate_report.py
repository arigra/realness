"""The gate's decisions, from val results only (pre-registration: docs/notes/rd_gate_prereg.md).

    python scripts/rd_gate_report.py select   # after the 4 grid runs: best (lr, epochs) by val primary
    python scripts/rd_gate_report.py gate     # after the gate seeds: PASS / FAIL / RUN SEED 3
    python scripts/rd_gate_report.py test     # after the single test evaluation: the reported table

select -> results/rd_gate/selected.json (never changed once written); gate -> results/rd_gate/gate.json, only
when decided. Ties in selection go to the lower lr, then fewer epochs.
"""
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_train import run_name  # noqa: E402

RES = REPO / "results" / "rd_gate"
CFG = yaml.safe_load((REPO / "configs" / "rd_gate.yaml").read_text())


def load(split, name):
    p = RES / split / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def grid_names():
    bb, g = CFG["model"]["backbone"], CFG["grid"]
    return [(lr, ep, run_name(bb, lr, ep, g["seed"])) for lr in g["lr"] for ep in g["epochs"]]


def select():
    rows = [(lr, ep, n, load("val", n)) for lr, ep, n in grid_names()]
    for lr, ep, n, r in rows:
        print(f"{n:28s} val primary {r['primary']:.4f}  box@0.3 {r['box_ap@0.3']:.4f}" if r else f"{n:28s} missing")
    missing = [n for *_, n, r in rows if r is None]
    if missing:
        sys.exit(f"grid incomplete: {missing}")
    lr, ep, n, r = max(rows, key=lambda t: (t[3]["primary"], -t[0], -t[1]))
    sel = {"backbone": CFG["model"]["backbone"], "lr": lr, "epochs": ep, "grid_run": n,
           "val_primary": r["primary"], "rule": "max val primary over the grid; ties: lower lr, fewer epochs"}
    p = RES / "selected.json"
    if p.exists():
        old = json.loads(p.read_text())
        if (old["lr"], old["epochs"]) != (lr, ep):
            sys.exit(f"selected.json says {old}, the grid now says {sel}: refusing to change a made selection")
    else:
        p.write_text(json.dumps(sel, indent=1))
    print("selected:", sel)
    return sel


def gate():
    sel = json.loads((RES / "selected.json").read_text())
    tm = load("val", "tmvanet")
    ratio = CFG["gate"]["ratio"]
    # Threshold (Ari, 2026-11-30): ratio x TMVA-Net val primary / GT round-trip ceiling, the ceiling being what
    # the val ground-truth masks score through the final converter settings (scripts/rd_gate_checks.py).
    chk = json.loads((RES / "checks.json").read_text())
    sel_conv = json.loads((RES / "tmvanet_variant.json").read_text())
    assert chk["roundtrip_calibrated_join"] == sel_conv["join_by_class"], "ceiling not from the final converter"
    ceiling = chk["roundtrip_calibrated_primary"]
    bar = ratio * tm["primary"] / ceiling
    print(f"TMVA-Net projected ({tm['variant']}): val primary {tm['primary']:.4f}; GT round-trip ceiling "
          f"{ceiling:.4f}; bar {ratio:.2f} x {tm['primary']:.4f} / {ceiling:.4f} = {bar:.4f}")
    seeds = CFG["gate"]["seeds"] + [CFG["gate"]["extra_seed"]]
    res = {}
    for s in seeds:
        n = run_name(sel["backbone"], sel["lr"], sel["epochs"], s)
        r = load("val", n)
        if r:
            res[s] = r["primary"]
            print(f"seed {s} {n:28s} val primary {r['primary']:.4f}  ratio {r['primary'] / (tm['primary'] / ceiling):.3f}  "
                  f"{'pass' if r['primary'] >= bar else 'fail'}")
    a, b = CFG["gate"]["seeds"]
    if a not in res or b not in res:
        sys.exit("gate seeds not finished")
    ok = {s: v >= bar for s, v in res.items()}
    if ok[a] == ok[b]:
        decision = "PASS" if ok[a] else "FAIL"
    elif CFG["gate"]["extra_seed"] in res:
        decision = "PASS" if sum(ok.values()) >= 2 else "FAIL"
    else:
        print(f"seeds split: run seed {CFG['gate']['extra_seed']}; 2 of 3 must pass")
        return
    out = {"decision": decision, "tmvanet_val_primary": tm["primary"], "gt_roundtrip_ceiling": ceiling, "bar": bar, "ratio": ratio,
           "seed_val_primary": res, "selected": sel, "backbone": sel["backbone"]}
    (RES / "gate.json").write_text(json.dumps(out, indent=1))
    print("GATE:", decision)


def test():
    g = json.loads((RES / "gate.json").read_text())
    print(f"gate on val: {g['decision']}")
    for f in sorted((RES / "test").glob("*.json")):
        r = json.loads(f.read_text())
        print(f"{r['name']:28s} test primary {r['primary']:.4f}  c@1 {r['centre_ap@1']:.4f}  c@2 {r['centre_ap@2']:.4f}"
              f"  c@4 {r['centre_ap@4']:.4f}  box@0.3 {r['box_ap@0.3']:.4f}")


if __name__ == "__main__":
    {"select": select, "gate": gate, "test": test}[sys.argv[1]]()
