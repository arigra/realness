"""AUDIT A19: does the pedestrian scatterer swap (eng_obj_ped vs coherent) change the SUPERVISION through the spread box?
Cached labels compared object by object (numpy only; no project imports): same keys/sample order/object counts/classes
required; per class: identical boxes, centre shift, extent change; plus the signal: in-box peak (dB above the frame
median) and box-centre-to-peak distance, so a box change can be told apart from a signal change.
-> audit/out/a19_engped_boxes.json"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
CUR = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
A = Path(__file__).resolve().parents[1]
DBU = 119.08313902425246 - 37.59535773996415
CL = ("pedestrian", "cyclist", "car")
P = {"coherent": CUR / "coherent/rd_task", "eng_obj_ped": CUR / "coherent_engine/obj_ped/rd_task",
     "eng_objects": CUR / "coherent_engine/objects/rd_task"}
res = {}
for split in ("train", "val"):
    Z = {k: dict(np.load(v / f"{split}.npz")) for k, v in P.items()}
    a = Z["coherent"]
    tail = lambda z: ["/".join(str(k).split("/")[-2:]) for k in z["keys"]]
    for other in ("eng_obj_ped", "eng_objects"):
        b = Z[other]
        r = {"keys_equal": tail(a) == tail(b), "sample_idx_equal": bool(np.array_equal(a["sample_idx"], b["sample_idx"])),
             "n_obj_equal": bool(np.array_equal(a["n_obj"], b["n_obj"]))}
        # per frame, per class: optimal assignment on box-centre distance (gate 8 cells); unmatched = dropped / added
        ba, bb = np.concatenate([[0], np.cumsum(a["n_obj"])]), np.concatenate([[0], np.cumsum(b["n_obj"])])
        pairs, dropped, added = [], np.zeros(3, int), np.zeros(3, int)
        added_objs = []
        for i in range(len(a["n_obj"])):
            A_, B_ = a["objs"][ba[i]:ba[i + 1]], b["objs"][bb[i]:bb[i + 1]]
            xa, xb = a["rd"][a["sample_idx"][i]], b["rd"][b["sample_idx"][i]]
            for k in range(3):
                ia, ib = np.flatnonzero(A_[:, 0] == k), np.flatnonzero(B_[:, 0] == k)
                ok_a, ok_b = set(), set()
                if len(ia) and len(ib):
                    ca = np.stack([(A_[ia, 1] + A_[ia, 3]) / 2, (A_[ia, 2] + A_[ia, 4]) / 2], 1)
                    cb = np.stack([(B_[ib, 1] + B_[ib, 3]) / 2, (B_[ib, 2] + B_[ib, 4]) / 2], 1)
                    cost = np.hypot(ca[:, None, 0] - cb[None, :, 0], ca[:, None, 1] - cb[None, :, 1])
                    for u, v in zip(*linear_sum_assignment(cost)):
                        if cost[u, v] <= 8:
                            ok_a.add(u); ok_b.add(v); pairs.append((k, A_[ia[u]], B_[ib[v]], xa, xb))
                dropped[k] += len(ia) - len(ok_a); added[k] += len(ib) - len(ok_b)
                added_objs += [(k, B_[ib[v]], xb) for v in range(len(ib)) if v not in ok_b]
        def sig(x, o):
            sub = x[o[1]:o[3] + 1, o[2]:o[4] + 1]; pi, pj = np.unravel_index(np.argmax(sub), sub.shape)
            return (sub.max() - np.median(x)) * DBU, float(np.hypot(o[1] + pi - (o[1] + o[3]) / 2, o[2] + pj - (o[2] + o[4]) / 2))
        r["objects_coherent_by_class"] = np.bincount(a["objs"][:, 0], minlength=3).tolist()
        r[f"objects_{other}_by_class"] = np.bincount(b["objs"][:, 0], minlength=3).tolist()
        r["labels_dropped_by_class"], r["labels_added_by_class"] = dropped.tolist(), added.tolist()
        ad = [q for q in added_objs if q[0] == 0]
        if ad:
            sg = np.array([sig(q[2], q[1]) for q in ad]); ex = np.array([q[1][3:5] - q[1][1:3] + 1 for q in ad])
            r["added_pedestrian_labels"] = {"n": len(ad), "inbox_peak_db_above_frame_median_median": float(np.median(sg[:, 0])),
                "inbox_peak_db_p10_p90": [float(np.percentile(sg[:, 0], 10)), float(np.percentile(sg[:, 0], 90))],
                "extent_median_rxd": np.median(ex, 0).tolist()}
        for k, c in enumerate(CL):
            P_ = [q for q in pairs if q[0] == k]
            if not P_:
                continue
            oa = np.array([q[1] for q in P_]); ob = np.array([q[2] for q in P_])
            sh = np.hypot((oa[:, 1] + oa[:, 3]) / 2 - (ob[:, 1] + ob[:, 3]) / 2, (oa[:, 2] + oa[:, 4]) / 2 - (ob[:, 2] + ob[:, 4]) / 2)
            ea, eb = oa[:, 3:5] - oa[:, 1:3] + 1, ob[:, 3:5] - ob[:, 1:3] + 1
            sa = np.array([sig(q[3], q[1]) for q in P_]); sb = np.array([sig(q[4], q[2]) for q in P_])
            r[c] = {"matched": len(P_), "identical_box": float((oa[:, 1:] == ob[:, 1:]).all(1).mean()),
                    "centre_shift_mean": float(sh.mean()), "centre_shift_median": float(np.median(sh)),
                    "centre_shift_p95": float(np.percentile(sh, 95)), "share_shift_gt1": float((sh > 1).mean()),
                    "share_shift_gt2": float((sh > 2).mean()),
                    "extent_median_rxd_coherent": np.median(ea, 0).tolist(), "extent_median_rxd_other": np.median(eb, 0).tolist(),
                    "extent_mean_rxd_coherent": ea.mean(0).tolist(), "extent_mean_rxd_other": eb.mean(0).tolist(),
                    "inbox_peak_db_above_frame_median_coherent_vs_other": [float(np.median(sa[:, 0])), float(np.median(sb[:, 0]))],
                    "centre_to_peak_median_coherent_vs_other": [float(np.median(sa[:, 1])), float(np.median(sb[:, 1]))]}
        res[f"{split}:coherent_vs_{other}"] = r
        print(split, other, json.dumps(r)[:1500], flush=True)
(A / "out/a19_engped_boxes.json").write_text(json.dumps(res, indent=1))
