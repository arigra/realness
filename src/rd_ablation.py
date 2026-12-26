"""Supervision ablation sets (docs/notes/supervision_ablation_prereg.md), built from CACHED datasets only.

Each set takes the RD maps of one cached set bit for bit and the boxes of another, object by object:
    abl_E1              maps real_scene_simobj     boxes real_scene_patch_all   (sim appearance, real-convention boxes)
    abl_E2              maps real_scene_patch_all  boxes real_scene_simobj      (real appearance, simulator boxes)
    abl_patch_simboxes  maps real_scene_patch      boxes real_scene_simobj      (step-6 maps, simulator boxes, all classes)
No simulation, no paste, no renormalisation: `rd` and `sample_idx` are copied from the map source; `n_obj` and the
class column must be identical in both sources; only the box columns (r1, d1, r2, d2) come from the box source.
Keys are "<set>/<seq>/<frame>"; the "<seq>/<frame>" part must be identical in both sources.

info.json "code_md5" is a DATA fingerprint (md5 of this file + the md5 of every input and output array), so the
truth runs' `synthetic_set_md5` identifies the data, not only the code (audit F9-a). build() never rebuilds a source
set: it only reads their cached npz, and it is a no-op when the stored fingerprint of the inputs still matches.

    python -m src.rd_ablation            # build all three (CPU, ~1 min each)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.rd_synth import SIMS, RDCache as _RDCache  # noqa: E402

CUR = SIMS / "current/carrada"
SRC = {"real_scene_simobj": CUR / "coherent_step7/real_scene_simobj/rd_task",
       "real_scene_patch_all": CUR / "coherent_step7/real_scene_patch_all/rd_task",
       "real_scene_patch": CUR / "coherent_step6/real_scene_patch/rd_task"}
SPEC = {"abl_E1": ("real_scene_simobj", "real_scene_patch_all"),          # (maps from, boxes from)
        "abl_E2": ("real_scene_patch_all", "real_scene_simobj"),
        "abl_patch_simboxes": ("real_scene_patch", "real_scene_simobj")}
SETS = tuple(SPEC)
OUT = {s: CUR / f"ablation/{s}/rd_task" for s in SETS}
ARRAYS = ("rd", "sample_idx", "keys", "n_obj", "objs")


def md5(a):
    a = np.ascontiguousarray(a)
    if a.dtype.kind == "U":
        return hashlib.md5("\n".join(a.tolist()).encode()).hexdigest()
    return hashlib.md5(a.view(np.uint8)).hexdigest()


def fingerprint(z):
    return {k: md5(z[k]) for k in ARRAYS}


def tail(keys):
    return np.array(["/".join(str(k).split("/")[-2:]) for k in keys])


class RDCache(_RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def _compose(maps, boxes, name):
    """The new split: maps' rd/sample_idx, boxes' box columns; refuses any structural mismatch."""
    assert np.array_equal(maps["sample_idx"], boxes["sample_idx"]), "sample order differs"
    assert np.array_equal(tail(maps["keys"]), tail(boxes["keys"])), "keys (seq/frame) differ"
    assert np.array_equal(maps["n_obj"], boxes["n_obj"]), "object counts differ"
    assert np.array_equal(maps["objs"][:, 0], boxes["objs"][:, 0]), "object classes differ"
    objs = maps["objs"].copy()
    objs[:, 1:] = boxes["objs"][:, 1:]
    keys = np.array([f"{name}/{t}" for t in tail(maps["keys"])])
    return {"rd": maps["rd"], "sample_idx": maps["sample_idx"], "keys": keys, "n_obj": maps["n_obj"], "objs": objs}


def build(source, force=False):
    out, (mp, bx) = OUT[source], SPEC[source]
    code = hashlib.md5(Path(__file__).read_bytes()).hexdigest()
    src_info = {s: json.loads((SRC[s] / "info.json").read_text()).get("code_md5") for s in (mp, bx)}
    info_p = out / "info.json"
    if info_p.exists() and not force:
        old = json.loads(info_p.read_text())
        if old.get("builder_md5") == code and old.get("source_code_md5") == src_info:
            return out
    out.mkdir(parents=True, exist_ok=True)
    info = {"source": source, "maps_from": mp, "boxes_from": bx, "builder_md5": code, "source_code_md5": src_info,
            "source_dirs": {mp: str(SRC[mp]), bx: str(SRC[bx])}}
    fp = {}
    for split in ("train", "val"):
        zm, zb = dict(np.load(SRC[mp] / f"{split}.npz")), dict(np.load(SRC[bx] / f"{split}.npz"))
        new = _compose(zm, zb, source)
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, **new)
        tmp.rename(out / f"{split}.npz")
        fp[split] = {"maps_source": fingerprint(zm), "boxes_source": fingerprint(zb), "output": fingerprint(new)}
        info[f"{split}_samples"] = int(len(new["sample_idx"]))
        info[f"{split}_objects"] = int(new["n_obj"].sum())
        info[f"{split}_objects_by_class"] = np.bincount(new["objs"][:, 0], minlength=3).tolist()
    info["fingerprints"] = fp
    info["code_md5"] = hashlib.md5(json.dumps([code, fp], sort_keys=True).encode()).hexdigest()   # data fingerprint
    info_p.write_text(json.dumps(info, indent=1))
    return out


if __name__ == "__main__":
    for s in ([a for a in sys.argv[1:] if not a.startswith("--")] or SETS):
        print(s, build(s, force="--force" in sys.argv), flush=True)
