"""AUDIT A1: compare cached TRAINING labels across the real-scene sets, object by object.
Independent: reads the cached npz files directly with numpy; no project code imported."""
import json, sys
from pathlib import Path
import numpy as np

SIM = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
SETS = {"real_scene_simobj": "coherent_step7/real_scene_simobj", "real_scene_patch": "coherent_step6/real_scene_patch",
        "real_scene_patch_all": "coherent_step7/real_scene_patch_all", "real_bg_simobj": "coherent_step8/real_bg_simobj",
        "real_bg_patch_all": "gap_ladder/real_bg_patch_all", "real_patch_shuffled": "gap_ladder/real_patch_shuffled"}
CLS = ("pedestrian", "cyclist", "car")
OUT = Path(__file__).resolve().parents[1] / "out"
split = sys.argv[1] if len(sys.argv) > 1 else "train"


def load(name):
    z = np.load(SIM / SETS[name] / "rd_task" / f"{split}.npz", mmap_mode="r")
    n = z["n_obj"]; b = np.concatenate([[0], np.cumsum(n)])
    objs = z["objs"]
    return {"keys": [k.split("/", 1)[1] for k in z["keys"]], "n": n, "objs": [objs[b[i]:b[i + 1]] for i in range(len(n))]}


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return None
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "p95": float(np.percentile(x, 95)), "max": float(x.max()), "gt1": float((x > 1).mean()),
            "gt2": float((x > 2).mean()), "gt4": float((x > 4).mean())}


data = {k: load(k) for k in SETS}
ref = data["real_scene_simobj"]
res = {"split": split, "per_set_counts": {}, "pairs": {}}
for k, d in data.items():
    assert d["keys"] == ref["keys"], k
    flat = np.concatenate([o for o in d["objs"] if len(o)])
    ext = flat[:, 3:5] - flat[:, 1:3] + 1
    res["per_set_counts"][k] = {"objects": int(len(flat)), "by_class": np.bincount(flat[:, 0], minlength=3).tolist(),
                                "box_ext_range_median_by_class": [float(np.median(ext[flat[:, 0] == c, 0])) for c in range(3)],
                                "box_ext_dopp_median_by_class": [float(np.median(ext[flat[:, 0] == c, 1])) for c in range(3)],
                                "box_ext_range_p5_p95": [[float(np.percentile(ext[flat[:, 0] == c, 0], q)) for q in (5, 95)] for c in range(3)],
                                "box_ext_dopp_p5_p95": [[float(np.percentile(ext[flat[:, 0] == c, 1], q)) for q in (5, 95)] for c in range(3)]}

PAIRS = [("real_scene_simobj", "real_scene_patch"), ("real_scene_simobj", "real_scene_patch_all"),
         ("real_scene_patch", "real_scene_patch_all"), ("real_scene_simobj", "real_bg_simobj"),
         ("real_scene_patch_all", "real_bg_patch_all"), ("real_scene_patch_all", "real_patch_shuffled"),
         ("real_bg_simobj", "real_bg_patch_all")]
for a, b in PAIRS:
    A, B = data[a], data[b]
    same_count = sum(len(x) == len(y) for x, y in zip(A["objs"], B["objs"]))
    same_cls = sum(len(x) == len(y) and (x[:, 0] == y[:, 0]).all() for x, y in zip(A["objs"], B["objs"]))
    per = {c: {"box_identical": 0, "centre_identical": 0, "ext_identical": 0, "n": 0, "disp": [], "dr": [], "dd": [], "dext_r": [], "dext_d": []} for c in range(3)}
    for x, y in zip(A["objs"], B["objs"]):
        if len(x) != len(y) or not (x[:, 0] == y[:, 0]).all():
            continue
        for p, q in zip(x, y):
            c = int(p[0]); s = per[c]; s["n"] += 1
            s["box_identical"] += int((p == q).all())
            cp = np.array([(p[1] + p[3]) / 2, (p[2] + p[4]) / 2]); cq = np.array([(q[1] + q[3]) / 2, (q[2] + q[4]) / 2])
            s["centre_identical"] += int((cp == cq).all())
            ep, eq = p[3:5] - p[1:3] + 1, q[3:5] - q[1:3] + 1
            s["ext_identical"] += int((ep == eq).all())
            s["disp"].append(float(np.hypot(*(cp - cq)))); s["dr"].append(float(cq[0] - cp[0])); s["dd"].append(float(cq[1] - cp[1]))
            s["dext_r"].append(int(eq[0] - ep[0])); s["dext_d"].append(int(eq[1] - ep[1]))
    out = {"samples": len(A["objs"]), "samples_same_count": int(same_count), "samples_same_classes": int(same_cls)}
    for c, s in per.items():
        n = max(s["n"], 1)
        out[CLS[c]] = {"n": s["n"], "pct_box_identical": 100 * s["box_identical"] / n, "pct_centre_identical": 100 * s["centre_identical"] / n,
                       "pct_extent_identical": 100 * s["ext_identical"] / n, "centre_disp": stats(s["disp"]),
                       "signed_dr_mean": float(np.mean(s["dr"])) if s["dr"] else None, "signed_dd_mean": float(np.mean(s["dd"])) if s["dd"] else None,
                       "abs_dr": stats(np.abs(s["dr"])), "abs_dd": stats(np.abs(s["dd"])),
                       "dext_range_mean": float(np.mean(s["dext_r"])) if s["dext_r"] else None, "dext_dopp_mean": float(np.mean(s["dext_d"])) if s["dext_d"] else None}
    res["pairs"][f"{a}__vs__{b}"] = out
(OUT / f"a1_box_compare_{split}.json").write_text(json.dumps(res, indent=1, default=int))
print(json.dumps(res["per_set_counts"], default=int))
for k, v in res["pairs"].items():
    print("\n", k, "samples same count/classes:", v["samples_same_count"], v["samples_same_classes"], "/", v["samples"])
    for c in CLS:
        o = v[c]; d = o["centre_disp"]
        if d: print(f"  {c:10s} n={o['n']:5d} box_id={o['pct_box_identical']:5.1f}% ctr_id={o['pct_centre_identical']:5.1f}% ext_id={o['pct_extent_identical']:5.1f}% disp mean={d['mean']:.2f} med={d['median']:.2f} sd={d['sd']:.2f} p95={d['p95']:.2f} max={d['max']:.1f} >1:{100*d['gt1']:.0f}% >2:{100*d['gt2']:.0f}% >4:{100*d['gt4']:.0f}% | dR={o['signed_dr_mean']:+.2f} dD={o['signed_dd_mean']:+.2f} dExtR={o['dext_range_mean']:+.1f} dExtD={o['dext_dopp_mean']:+.1f}")
