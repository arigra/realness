"""Checks of the RD gate pipeline, validation split only (results/rd_gate/checks.json).

1. Keys: the TMVA-Net dump and the RD cache cover the same frames in the same order.
2. mIoU match: RD mIoU recomputed from the dumped probabilities equals MVRSS's own Tester on validation.
3. GT round trip: MVRSS's dense RD masks, turned into objects as TMVA-Net's output is, against CARRADA's RD
   boxes: 'plain' (components, P-weighted centroid: the converter first planned) and 'calibrated' (per-class join
   and box centre from results/rd_gate/tmvanet_variant.json, the converter used). The calibrated score is the
   ceiling TMVA-Net's projection could reach with a perfect segmentation.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.rd_metric import evaluate, box_iou  # noqa: E402
from src.rd_tasks import RDSplit  # noqa: E402
from src.rd_yardstick import miou, seg_to_objects  # noqa: E402

DUMP = REPO / "data" / "rd_gate" / "tmvanet"


def main():
    val = RDSplit("carrada", "val")
    keys = json.loads((DUMP / "val_keys.json").read_text())
    out = {"keys_match": keys == val.keys, "n_frames": len(keys)}
    assert out["keys_match"], "dump and cache frames differ"

    probs = np.load(DUMP / "val_probs.npy", mmap_mode="r")
    mask = np.load(DUMP / "val_mask.npy")
    onehot = lambda m: np.eye(4, dtype=np.float32)[m].transpose(2, 0, 1)
    conf_iou = miou((probs[i].astype(np.float32) for i in range(len(mask))), (onehot(m) for m in mask))
    ref = json.loads((REPO / "results" / "rd_gate" / "tmvanet_mvrss_val.json").read_text())
    out["miou_from_dump"], out["miou_mvrss_tester"] = conf_iou[0], ref["rd_miou"]
    out["miou_by_class_from_dump"] = conf_iou[1].tolist()
    out["miou_match"] = abs(conf_iou[0] - ref["rd_miou"]) < 1e-4

    sel = json.loads((REPO / "results" / "rd_gate" / "tmvanet_variant.json").read_text())
    join = {int(c): j for c, j in sel["join"].items()}
    cal = [seg_to_objects(onehot(m), "argmax", "mean", 1, "box", join) for m in mask]
    sc = evaluate(cal, val.objects, val.classes)
    out.update({"roundtrip_calibrated_join": sel["join_by_class"], "roundtrip_calibrated_primary": sc["primary"],
                "roundtrip_calibrated_box_ap@0.3": sc["box_ap@0.3"],
                "roundtrip_calibrated_primary_by_class": {c: float(np.mean([sc[f"centre_ap@{r:g}/{c}"]
                                                                            for r in (1, 2, 4)]))
                                                          for c in val.classes}})
    dets = [seg_to_objects(onehot(m), "argmax", "mean", 1, "weighted") for m in mask]
    s = evaluate(dets, val.objects, val.classes)
    exact = n = 0
    misses = []
    for k, d, g in zip(keys, dets, val.objects):
        for row in g:
            n += 1
            same = d[d[:, 0] == row[0]]
            hit = len(same) and (box_iou(row[1:5].astype(float), same[:, 4:8]) == 1).any()
            exact += bool(hit)
            if not hit and len(misses) < 15:
                misses.append({"frame": k, "gt": row.tolist(), "objects": d[:, [0, 4, 5, 6, 7]].tolist()})
    out.update({"roundtrip_plain_exact_boxes": exact, "roundtrip_gt_boxes": n,
                "roundtrip_plain_primary": s["primary"], "roundtrip_plain_box_ap@0.5": s["box_ap@0.5"],
                "roundtrip_misses": misses})
    p = REPO / "results" / "rd_gate" / "checks.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "roundtrip_misses"}, indent=1, default=float))


if __name__ == "__main__":
    main()
