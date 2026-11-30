"""Score models with the common RD metric (pre-registration: docs/notes/rd_gate_prereg.md).

    python scripts/rd_eval.py --tmvanet-select                 # val only: calibrate join, choose the variant
    python scripts/rd_eval.py --run unet_lr0.001_e100_s1 --split val
    python scripts/rd_eval.py --run <name> --split test --final-test   # once, after the gate is decided
    python scripts/rd_eval.py --tmvanet --split test --final-test      # once, after the gate is decided

Results: results/rd_gate/<split>/<name>.json. The test split needs --final-test and results/rd_gate/gate.json
(written by rd_gate_report.py when the gate is decided), and never overwrites an existing test result.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.rd_detector import CenterNetRD  # noqa: E402
from src.rd_metric import evaluate  # noqa: E402
from src.rd_tasks import RDSplit  # noqa: E402
from src.rd_yardstick import VARIANTS, calibrate_join, seg_to_objects, variant_name  # noqa: E402

RES = REPO / "results" / "rd_gate"
DUMP = REPO / "data" / "rd_gate" / "tmvanet"
SEL = RES / "tmvanet_variant.json"


def _tmvanet_dets(args):
    split, variant, join = args
    probs = np.load(DUMP / f"{split}_probs.npy", mmap_mode="r")
    return [seg_to_objects(probs[i].astype(np.float32), join=join, **variant) for i in range(len(probs))]


def tmvanet_select():
    val = RDSplit("carrada", "val")
    assert json.loads((DUMP / "val_keys.json").read_text()) == val.keys
    masks = np.load(DUMP / "val_mask.npy")
    join, table = calibrate_join(masks, val.objects, len(val.classes))
    print("join per class (val GT masks):", {val.classes[c]: j for c, j in join.items()})
    with Pool(12) as pool:
        all_dets = pool.map(_tmvanet_dets, [("val", v, join) for v in VARIANTS])
    scores = {variant_name(v): evaluate(d, val.objects, val.classes) for v, d in zip(VARIANTS, all_dets)}
    for name, s in sorted(scores.items(), key=lambda kv: -kv[1]["primary"]):
        print(f"{name:32s} primary {s['primary']:.4f}  box@0.3 {s['box_ap@0.3']:.4f}")
    best = max(VARIANTS, key=lambda v: scores[variant_name(v)]["primary"])
    SEL.write_text(json.dumps({
        "variant": best, "join": {str(c): j for c, j in join.items()},
        "join_by_class": {val.classes[c]: j for c, j in join.items()},
        "join_roundtrip_table": {str(j): dict(zip(val.classes, t)) for j, t in table.items()},
        "val_primary_by_variant": {k: s["primary"] for k, s in scores.items()},
        "chosen_on": "val (Validation split), maximising TMVA-Net's own primary score"}, indent=1))
    write(RES / "val" / "tmvanet.json", {"name": "tmvanet", "model": "benchmarks/runs/carrada/final_model.pt",
                                          "variant": variant_name(best), "join": join,
                                          **scores[variant_name(best)]})
    print("chosen:", variant_name(best), scores[variant_name(best)]["primary"])


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
    print(f"wrote {path}")


def guard_test(name, final_test):
    out = RES / "test" / f"{name}.json"
    if not final_test:
        sys.exit("test split: pass --final-test (scored once, after the gate is decided)")
    if not (RES / "gate.json").exists():
        sys.exit("test split: the gate is not decided yet (results/rd_gate/gate.json missing)")
    if out.exists():
        sys.exit(f"test split: {out} exists; the test set is scored once")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmvanet-select", action="store_true")
    ap.add_argument("--tmvanet", action="store_true")
    ap.add_argument("--run")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--cfg", default=str(REPO / "configs" / "rd_gate.yaml"))
    a = ap.parse_args()
    if a.tmvanet_select:
        return tmvanet_select()
    name = "tmvanet" if a.tmvanet else a.run
    if a.split == "test":
        guard_test(name, a.final_test)
    split = RDSplit("carrada", a.split)
    if a.tmvanet:
        sel = json.loads(SEL.read_text())
        assert json.loads((DUMP / f"{a.split}_keys.json").read_text()) == split.keys
        join = {int(c): j for c, j in sel["join"].items()}
        dets = _tmvanet_dets((a.split, sel["variant"], join))
        res = {"name": "tmvanet", "variant": variant_name(sel["variant"]), "join": join}
    else:
        from scripts.rd_train import GPUData, predict
        cfg = yaml.safe_load(Path(a.cfg).read_text())
        bb = a.run.split("_")[0]
        model = CenterNetRD(len(split.classes), cfg["model"]["in_frames"], bb, cfg["model"]["width"]).cuda()
        ckpt = REPO / "data" / "rd_gate" / "runs" / a.run / "final.pt"
        model.load_state_dict(torch.load(ckpt, map_location="cuda"))
        dets = predict(model, GPUData(split, torch.device("cuda")), cfg["eval"]["top_k"])
        res = {"name": a.run, "checkpoint": str(ckpt)}
    res.update(split=a.split, **evaluate(dets, split.objects, split.classes))
    write(RES / a.split / f"{name}.json", res)
    print(f"{name} {a.split}: primary {res['primary']:.4f}  box@0.3 {res['box_ap@0.3']:.4f}")


if __name__ == "__main__":
    main()
