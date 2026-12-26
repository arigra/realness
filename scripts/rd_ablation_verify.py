"""Independent check of the supervision-ablation sets (docs/notes/supervision_ablation_prereg.md). Does NOT import
src/rd_ablation.py: reads the cached npz files directly and recomputes everything.

Per set and split: rd bitwise-equal to the intended map source; box columns exactly equal to the intended box
source; class column, n_obj, sample order and "<seq>/<frame>" keys identical to both sources; scene ids (= <seq>)
identical; object-by-object correspondence between the map source's own boxes and the box source's boxes (optimal
same-class assignment on box-centre distance per frame must be the identity order); md5 fingerprints of rd, objs, keys
recomputed and compared with info.json. -> results/rd_ablation/build_check.json

    python scripts/rd_ablation_verify.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
CUR = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
SRC = {"real_scene_simobj": CUR / "coherent_step7/real_scene_simobj/rd_task",
       "real_scene_patch_all": CUR / "coherent_step7/real_scene_patch_all/rd_task",
       "real_scene_patch": CUR / "coherent_step6/real_scene_patch/rd_task"}
INTENDED = {"abl_E1": ("real_scene_simobj", "real_scene_patch_all"),
            "abl_E2": ("real_scene_patch_all", "real_scene_simobj"),
            "abl_patch_simboxes": ("real_scene_patch", "real_scene_simobj")}


def h(a):
    a = np.ascontiguousarray(a)
    if a.dtype.kind == "U":
        return hashlib.md5("\n".join(a.tolist()).encode()).hexdigest()
    return hashlib.md5(a.view(np.uint8)).hexdigest()


def tails(keys):
    return [("/".join(str(k).split("/")[-2:])) for k in keys]


def correspondence(objs_a, objs_b, n_obj):
    """Per frame, same-class optimal assignment of b's boxes to a's boxes by centre distance; identity = consistent."""
    b0 = np.concatenate([[0], np.cumsum(n_obj)])
    frames_multi = consistent = 0
    shift = {0: [], 1: [], 2: []}
    for i in range(len(n_obj)):
        A, B = objs_a[b0[i]:b0[i + 1]], objs_b[b0[i]:b0[i + 1]]
        ca = np.stack([(A[:, 1] + A[:, 3]) / 2, (A[:, 2] + A[:, 4]) / 2], 1) if len(A) else np.zeros((0, 2))
        cb = np.stack([(B[:, 1] + B[:, 3]) / 2, (B[:, 2] + B[:, 4]) / 2], 1) if len(B) else np.zeros((0, 2))
        for j in range(len(A)):
            shift[int(A[j, 0])].append(float(np.hypot(*(ca[j] - cb[j]))))
        if len(A) < 2:
            continue
        frames_multi += 1
        cost = np.hypot(ca[:, None, 0] - cb[None, :, 0], ca[:, None, 1] - cb[None, :, 1])
        cost[A[:, 0][:, None] != B[:, 0][None, :]] = 1e6
        r, c = linear_sum_assignment(cost)
        consistent += bool((c[np.argsort(r)] == np.arange(len(A))).all())
    st = {("pedestrian", "cyclist", "car")[k]: {"n": len(v), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
                                                 "max": float(np.max(v))} for k, v in shift.items() if v}
    return {"frames_with_2plus_objects": frames_multi, "identity_assignment": consistent,
            "identity_share": consistent / max(1, frames_multi), "box_centre_shift_map_source_vs_box_source": st}


res, ok_all = {}, True
for name, (mp, bx) in INTENDED.items():
    out = CUR / f"ablation/{name}/rd_task"
    info = json.loads((out / "info.json").read_text())
    r = {"maps_from": mp, "boxes_from": bx, "info_matches_intent": info["maps_from"] == mp and info["boxes_from"] == bx}
    for split in ("train", "val"):
        z, zm, zb = (dict(np.load(p / f"{split}.npz")) for p in (out, SRC[mp], SRC[bx]))
        t, tm, tb = tails(z["keys"]), tails(zm["keys"]), tails(zb["keys"])
        c = {
            "rd_bitwise_equal_maps_source": bool(z["rd"].dtype == zm["rd"].dtype and np.array_equal(z["rd"], zm["rd"])
                                                 and h(z["rd"]) == h(zm["rd"])),
            "rd_differs_from_box_source": bool(not np.array_equal(z["rd"], zb["rd"])),
            "boxes_equal_box_source": bool(np.array_equal(z["objs"][:, 1:], zb["objs"][:, 1:])),
            "classes_equal_both_sources": bool(np.array_equal(z["objs"][:, 0], zm["objs"][:, 0])
                                               and np.array_equal(z["objs"][:, 0], zb["objs"][:, 0])),
            "n_obj_equal_both": bool(np.array_equal(z["n_obj"], zm["n_obj"]) and np.array_equal(z["n_obj"], zb["n_obj"])),
            "sample_order_equal_both": bool(np.array_equal(z["sample_idx"], zm["sample_idx"])
                                            and np.array_equal(z["sample_idx"], zb["sample_idx"])),
            "keys_equal_both": t == tm == tb,
            "scene_ids_equal_both": [k.split("/")[0] for k in t] == [k.split("/")[0] for k in tm] == [k.split("/")[0] for k in tb],
            "key_prefix_is_set_name": all(str(k).startswith(name + "/") for k in z["keys"]),
        }
        c["object_correspondence"] = correspondence(zm["objs"], zb["objs"], z["n_obj"])
        fp = {"rd": h(z["rd"]), "objs": h(z["objs"]), "keys": h(z["keys"]), "sample_idx": h(z["sample_idx"]), "n_obj": h(z["n_obj"])}
        c["fingerprints"] = fp
        c["fingerprints_match_info_json"] = all(info["fingerprints"][split]["output"][k] == v for k, v in fp.items())
        c["samples"], c["objects"] = int(len(z["sample_idx"])), int(z["n_obj"].sum())
        c["objects_by_class"] = np.bincount(z["objs"][:, 0], minlength=3).tolist()
        c["box_cols_changed_vs_maps_source_share"] = float((z["objs"][:, 1:] != zm["objs"][:, 1:]).any(1).mean())
        c["box_cols_changed_by_class"] = {cl: float((z["objs"][z["objs"][:, 0] == k, 1:] != zm["objs"][zm["objs"][:, 0] == k, 1:]).any(1).mean())
                                          for k, cl in enumerate(("pedestrian", "cyclist", "car"))}
        checks = [v for k, v in c.items() if isinstance(v, bool)] + [c["fingerprints_match_info_json"]]
        c["ALL_PASS"] = all(checks)
        ok_all &= c["ALL_PASS"] and r["info_matches_intent"]
        r[split] = c
        print(name, split, "ALL_PASS" if c["ALL_PASS"] else "FAIL", {k: v for k, v in c.items() if isinstance(v, bool)},
              "identity", round(c["object_correspondence"]["identity_share"], 4), flush=True)
    res[name] = r
res["ALL_SETS_PASS"] = bool(ok_all)
p = REPO / "results/rd_ablation/build_check.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(res, indent=1))
print("ALL_SETS_PASS", ok_all)
