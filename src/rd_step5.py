"""Step 5: are the car and cyclist models what makes the new simulator bad? (pre-registration:
docs/notes/rd_step5_prereg.md). Four sets on the coherent simulator, same scenes and seeds as `coherent`:

  real_car_patch   every simulated car is removed from the render and replaced by a REAL car track from the real
                   CARRADA TRAIN maps, pasted at the simulated label position, frame by frame
  real_cyc_patch   the same for cyclists
  car_fixed        coherent's car + spinning-wheel micro-Doppler (4 rolling rims) + persistent body scatterers along
                   the car's length; the two power shares are chosen so the mean signal profiles match real train
  cyc_fixed        coherent's cyclist with a larger rolling-rim share + pedalling feet, chosen the same way

Real patches (real_*_patch). Real tracks: one labelled instance of the class (annotations_instance_oriented.json)
over SEQ_LEN = 12 consecutive frames of a real TRAIN sequence (windows start every 4 frames). Per frame: the peak =
the maximum cell inside the real box; the patch = 31 range x 21 Doppler cells around it (Doppler circular); its
floor = the patch median. A window is used only if every frame's patch lies inside the range axis and contains no
other labelled box. A simulated object gets the window whose mean peak range is among the 20 nearest to the
object's mean label range, and of those the nearest in mean Doppler (circular). Frame i of the window goes to
frame i of the sequence, at the object's label position (peak on the rounded label cell), only in frames where the
simulator labels the object:
    x = (1 - w) * x_sim + w * (x_real - floor_real + floor_sim)
with x_sim the map without the object (in the set's normalised units, after rd_synth's normalisation), floor_sim
its median over the same 31 x 21 window, and w = 1 inside, a raised-cosine taper over the outer 4 cells; w = 0 on
the zero-Doppler columns (bins 31-33) of the source and of the target that are 2+ cells from the peak column, so
the real static stripe is not moved to a wrong velocity and the simulator's own static stripe is kept. The box is
the real box, translated with the peak (range and Doppler clipped to the grid). The other classes are coherent's.

Fixed models (car_fixed, cyc_fixed). New scatterers draw their phases and scintillation from a second generator
(SWAP_SEED + seed), so the scene and every other draw are coherent's. The object's total RCS keeps coherent's
definition: the new shares are added and the whole cloud is scaled back by 1 / (1 + added shares).
  car: rims = 4 wheels x 12 points (radius 0.33 m, at +-0.46 width / +-0.34 length, pure rolling, exact velocities),
       share CAR_PARAMS["rim"] of the total; body = points every 0.25 m along the centre line at half height, moving
       with the body, never shadowed, share CAR_PARAMS["body"].
  cyclist: coherent's 30% rim share becomes CYC_PARAMS["rim"]; plus 2 feet on a 0.17 m crank (one crank turn per
       5 m travelled), share CYC_PARAMS["feet"]. The remaining fixed points keep their relative weights.
The shares were chosen by scripts/rd_step5_calibrate.py (real train vs simulated train seeds; no val, no test, no
detector score): the grid point whose mean range + Doppler signal profiles (scripts/rd_patches.py) are closest (L1)
to real train's. The calibration was stopped early on Ari's instruction (10 of 16 car points, 5 of 8 cyclist
points); the best point done is used. For the cyclist that is coherent's own model (rim 0.30, feet ~0), so
cyc_fixed is coherent with 2 negligible extra scatterers per cyclist (share 1e-6).
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.rd_synth import (D, N_TRAIN_SEQ, N_VAL_SEQ, R, SEED0, SEQ_LEN, SIMS, RDCache as _RDCache, _coherent_cls,
                          _objects, real_input_stats)
from src.rd_tasks import CARRADA, N_FRAMES, RDSplit

SETS = ("real_car_patch", "real_cyc_patch", "car_fixed", "cyc_fixed")
OUT = {s: SIMS / f"current/carrada/coherent_step5/{s}/rd_task" for s in SETS}
CODE = ("src/rd_step5.py", "src/rd_synth.py", "src/coherent_sim.py", "src/rd_tasks.py")
SWAP_SEED = 1_000_000_000
PASTE = {"real_car_patch": 3, "real_cyc_patch": 2}     # simulator class ids (1 ped, 2 cyc, 3 car)
HR, HD, TAPER, NEAREST, STRIDE, ZERO = 15, 10, 4, 20, 4, 32
CAR_PARAMS = {"rim": 0.25, "body": 1.0}                # results/rd_step5/calibration.json (stopped early, best so far)
CYC_PARAMS = {"rim": 0.30, "feet": 1e-6}               # = coherent's cyclist: no tried change was closer to real


# ------------------------------------------------------------------ fixed object models
def _rolling_rim(v, radius, theta):
    """Pure rolling along body +y: forward offset, height, forward velocity, vertical velocity."""
    return (radius * torch.sin(theta), radius + radius * torch.cos(theta), v + v * torch.cos(theta),
            -v * torch.sin(theta))


def _extra_cloud(o, t, lx, ly, lz, lvf, lvz, rcs, phase0):
    """Scatterers given in the body frame (x right, y forward) with forward / vertical velocities."""
    from src import coherent_sim as cs
    ox, oy = cs._rotate_local(lx, ly, o.heading_rad)
    vx, vy = cs._rotate_local(torch.zeros_like(lvf), lvf, o.heading_rad)
    cx, cy = o.centre(t)
    n = lx.numel()
    return cs.ScattererCloud(x=cx + ox, y=cy + oy, z=lz, vx=vx, vy=vy, vz=lvz, rcs_dbsm=rcs, phase0=phase0,
                             object_id=torch.full((n,), o.object_id, dtype=torch.long),
                             class_id=torch.full((n,), o.class_id, dtype=torch.long),
                             is_static=torch.full((n,), o.speed_mps <= 1e-6, dtype=torch.bool))


def _scale(cloud, db):
    cloud.rcs_dbsm = cloud.rcs_dbsm - db
    return cloud


def car_fixed_cloud(o, t, ex, p):
    from src import coherent_sim as cs
    base = cs._vehicle_cloud(o, t, (0.0, 0.0))
    v, r_w = o.speed_mps, 0.33
    theta = ex["rim_theta0"] + torch.arange(12) * (2 * math.pi / 12) + (max(v, 0.05) / r_w) * t
    fy, z, vf, vz = _rolling_rim(v, r_w, theta)                           # [4, 12]
    wx = torch.tensor([-0.46, 0.46, -0.46, 0.46])[:, None] * o.width_m
    wy = torch.tensor([-0.34, -0.34, 0.34, 0.34])[:, None] * o.length_m
    rim = _extra_cloud(o, t, wx.expand(-1, 12).reshape(-1), (wy + fy).reshape(-1), z.reshape(-1), vf.reshape(-1),
                       vz.reshape(-1), o.total_rcs_dbsm + 10 * math.log10(p["rim"] / 48) + ex["rim_scint"],
                       ex["rim_phase0"])
    ny = ex["body_y"].numel()
    body = _extra_cloud(o, t, torch.zeros(ny), ex["body_y"], torch.full((ny,), 0.5 * o.height_m),
                        torch.full((ny,), float(v)), torch.zeros(ny),
                        o.total_rcs_dbsm + 10 * math.log10(p["body"] / ny) + ex["body_scint"], ex["body_phase0"])
    clouds = [base, rim, body] if base.n else [rim, body]
    return _scale(cs.ScattererCloud.cat(clouds), 10 * math.log10(1 + p["rim"] + p["body"]))


def cyc_fixed_cloud(o, t, ex, p):
    from src import coherent_sim as cs
    base = cs._bicycle_cloud(o, t)                     # 6 fixed points + 24 rim points (rim share 0.30)
    lin = cs.db_to_power(base.rcs_dbsm)
    fixed, rim = lin[:6], lin[6:]
    rim = rim / rim.sum() * p["rim"]                   # rim share 0.30 -> p["rim"], fixed points share the rest
    fixed = fixed / fixed.sum() * (1 - p["rim"])
    total = cs.db_to_power(torch.tensor(float(o.total_rcs_dbsm)))
    base.rcs_dbsm = cs.power_to_db(torch.cat([fixed, rim]) / (fixed.sum() + rim.sum()) * total)
    v = o.speed_mps
    crank = ex["crank0"] + 2 * math.pi * v / 5.0 * t + torch.tensor([0.0, math.pi])
    w = 2 * math.pi * v / 5.0
    fy, fz = 0.17 * torch.sin(crank), 0.30 + 0.17 * torch.cos(crank)
    feet = _extra_cloud(o, t, torch.tensor([-0.12, 0.12]), fy, fz, v + 0.17 * w * torch.cos(crank),
                        -0.17 * w * torch.sin(crank),
                        o.total_rcs_dbsm + 10 * math.log10(p["feet"] / 2) + ex["feet_scint"], ex["feet_phase0"])
    return _scale(cs.ScattererCloud.cat([base, feet]), 10 * math.log10(1 + p["feet"]))


# ------------------------------------------------------------------ simulator
def step5_simulator(name, seed, device=None, params=None):
    """The coherent simulator (with rd_synth's boxes) for set `name` and one sequence seed. params: override the
    model shares (calibration only)."""
    from src import coherent_sim as cs
    assert name in SETS, name
    dev = torch.device("cuda") if device is None else device
    p = dict(params) if params is not None else dict(CAR_PARAMS if name == "car_fixed" else CYC_PARAMS)
    if name in ("car_fixed", "cyc_fixed"):
        assert all(v is not None for v in p.values()), f"{name}: shares not set ({p})"

    class Step5(_coherent_cls()):
        def _extra(self, o):
            if o.object_id not in self.extras:
                r = self.rnd2
                if o.model == "vehicle":
                    ny = max(2, int(round((o.length_m - 0.5) / 0.25)) + 1)
                    self.extras[o.object_id] = {
                        "rim_theta0": r.u(0.0, cs.TAU, (4, 1)), "rim_phase0": r.u(0.0, cs.TAU, (48,)),
                        "rim_scint": r.n(0.0, 2.5, (48,)), "body_y": torch.linspace(-o.length_m / 2 + 0.25,
                                                                                     o.length_m / 2 - 0.25, ny),
                        "body_phase0": r.u(0.0, cs.TAU, (ny,)), "body_scint": r.n(0.0, 2.5, (ny,))}
                else:
                    self.extras[o.object_id] = {"crank0": float(r.u(0.0, cs.TAU)), "feet_phase0": r.u(0.0, cs.TAU, (2,)),
                                                "feet_scint": r.n(0.0, 2.5, (2,))}
            return self.extras[o.object_id]

        def _cloud(self, o, t):
            if name == "car_fixed" and o.model == "vehicle":
                return car_fixed_cloud(o, t, self._extra(o), p)
            if name == "cyc_fixed" and o.model == "bicycle":
                return cyc_fixed_cloud(o, t, self._extra(o), p)
            return cs.object_cloud(o, t, (0.0, 0.0))

        def gen_sequence(self):
            """CarradaSimulator.gen_sequence; real_*_patch: the class is labelled but not rendered."""
            self._trajectory_rejections = 0
            self.extras = {}
            static = self._static()
            objects = self._objects()
            drop = PASTE.get(name)
            frames, labels = [], []
            for i in range(self.L):
                t = i * self.spec.frame_interval_s
                obj_clouds = [self._cloud(o, t) for o in objects]
                shown = [c for o, c in zip(objects, obj_clouds) if o.class_id != drop]
                ego = cs.EgoState()
                frames.append(self.renderer.render(cs.ScattererCloud.cat([static, *shown]), ego))
                labels.append(self._labels_for_frame(objects, obj_clouds, ego, self.sc.label_mode,
                                                     self.sc.label_snr_threshold_db, time_s=t))
            return {"x": torch.stack(frames), "labels": labels, "classes": [o.class_id for o in objects],
                    "meta": {"sensor": self.spec.name, "physics": "coherent", "step5": name,
                             "trajectory_sampling_rejections": self._trajectory_rejections}}

    sim = Step5(spec=cs.CARRADA_SPEC, seq_len=SEQ_LEN, generator=torch.Generator().manual_seed(seed), device=dev,
                calibration=cs.CalibrationProfile())
    sim.g2 = torch.Generator().manual_seed(SWAP_SEED + seed)
    sim.rnd2 = cs._Random(generator=sim.g2)
    return sim


# ------------------------------------------------------------------ real tracks
def real_windows(cls_id):
    """Real TRAIN windows of one class (simulator class id): list of dicts with mean range / Doppler of the peak and
    per frame (rd index, peak r, peak d, floor, box offsets from the peak). Returns (windows, real split, stats)."""
    real = RDSplit("carrada", "train")
    offset = {}
    for k, t in zip(real.keys, real.sample_idx):
        seq, frame = str(k).split("/")
        offset.setdefault(seq, int(t) - int(frame))
    inst = json.loads((CARRADA / "annotations_instance_oriented.json").read_text())
    rd = real.rd
    windows, stats = [], {"instances": 0, "windows_tried": 0, "rejected_edge": 0, "rejected_other_box": 0}
    for seq in sorted(offset):
        boxes = json.loads((CARRADA / seq / "annotations" / "box" / "range_doppler_light.json").read_text())
        for iid, frames in sorted(inst.get(seq, {}).items()):
            fr = sorted(frames)
            b0 = frames[fr[0]]["range_doppler"]["box"]
            b0 = [b0[0][0], b0[0][1], b0[1][0], b0[1][1]]
            lab = [c for b, c in zip(boxes.get(fr[0], {"boxes": []})["boxes"], boxes.get(fr[0], {"labels": []})["labels"])
                   if list(map(int, b)) == b0]
            if not lab or int(lab[0]) != cls_id:
                continue
            stats["instances"] += 1
            idx = [int(f) for f in fr]
            runs, start = [], 0
            for j in range(1, len(idx) + 1):
                if j == len(idx) or idx[j] != idx[j - 1] + 1:
                    runs.append(fr[start:j])
                    start = j
            for run in runs:
                for a in range(0, len(run) - SEQ_LEN + 1, STRIDE):
                    stats["windows_tried"] += 1
                    w = _window(rd, offset[seq], run[a:a + SEQ_LEN], frames, boxes, stats)
                    if w is not None:
                        w.update(seq=seq, instance=iid, start=run[a])
                        windows.append(w)
    return windows, real, stats


def _window(rd, off, frames, inst_frames, boxes, stats):
    per = []
    for f in frames:
        b = inst_frames[f]["range_doppler"]["box"]
        r1, d1, r2, d2 = b[0][0], b[0][1], b[1][0], b[1][1]
        x = rd[off + int(f)]
        sub = x[r1:r2 + 1, d1:d2 + 1]
        pi, pj = np.unravel_index(np.argmax(sub), sub.shape)
        pr, pd = r1 + pi, d1 + pj
        if pr - HR < 0 or pr + HR >= R:
            stats["rejected_edge"] += 1
            return None
        patch_cols = set((np.arange(pd - HD, pd + HD + 1) % D).tolist())
        for ob in boxes.get(f, {"boxes": []})["boxes"]:
            ob = list(map(int, ob))
            if ob == [r1, d1, r2, d2]:
                continue
            if ob[0] <= pr + HR and ob[2] >= pr - HR and patch_cols & set(range(ob[1], ob[3] + 1)):
                stats["rejected_other_box"] += 1
                return None
        patch = x[pr - HR:pr + HR + 1][:, np.arange(pd - HD, pd + HD + 1) % D]
        per.append({"rd": off + int(f), "r": int(pr), "d": int(pd), "floor": float(np.median(patch)),
                    "box": (r1 - pr, d1 - pd, r2 - pr, d2 - pd)})
    ang = np.angle(np.exp(2j * np.pi * np.array([q["d"] for q in per]) / D).mean()) * D / (2 * np.pi) % D
    return {"frames": per, "mean_r": float(np.mean([q["r"] for q in per])), "mean_d": float(ang)}


def choose(windows, mean_r, mean_d):
    rs = np.array([w["mean_r"] for w in windows])
    near = np.argsort(np.abs(rs - mean_r), kind="stable")[:NEAREST]
    dd = np.array([min(abs(windows[k]["mean_d"] - mean_d), D - abs(windows[k]["mean_d"] - mean_d)) for k in near])
    return int(near[np.argmin(dd)])


def taper():
    def one(h):
        n = 2 * h + 1
        w = np.ones(n)
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(TAPER) + 1) / (TAPER + 1))
        w[:TAPER], w[-TAPER:] = ramp, ramp[::-1]
        return w
    return np.outer(one(HR), one(HD)).astype(np.float32)


# ------------------------------------------------------------------ builder (step 2's format, size and seeds)
class RDCache(_RDCache):
    def __init__(self, source, split):
        z = np.load(OUT[source] / f"{split}.npz")
        self.dataset, self.split = f"synthetic:{source}", split
        self.rd, self.sample_idx, self.keys = z["rd"], z["sample_idx"], list(z["keys"])
        bounds = np.concatenate([[0], np.cumsum(z["n_obj"])])
        self.objects = [z["objs"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        self.classes = ("pedestrian", "cyclist", "car")
        self.n_doppler_wrap = None


def _split(source, split, windows=None):
    """Raw maps (dB), samples and objects; for real_*_patch also the paste list [(frame index, window, frame i,
    r0, d0)] and the boxes are the real ones translated."""
    n_seq = N_TRAIN_SEQ if split == "train" else N_VAL_SEQ
    rd = np.zeros((n_seq * SEQ_LEN, R, D), np.float32)
    keys, sample_idx, objs, pastes = [], [], [], []
    cls = PASTE.get(source)
    for i in range(n_seq):
        o = step5_simulator(source, SEED0[split] + i).gen_sequence()
        x = o["x"].float().cpu().numpy()
        assert x.shape == (SEQ_LEN, R, D), x.shape
        rd[i * SEQ_LEN:(i + 1) * SEQ_LEN] = x
        if cls is not None:
            seen = {}
            for t, fl in enumerate(o["labels"]):
                for lab in fl:
                    if lab["cls"] == cls:
                        seen.setdefault(lab["id"], []).append((t, lab))
            for oid, ls in seen.items():
                mr = float(np.mean([lab["range_bin"] for _, lab in ls]))
                md = float(np.angle(np.exp(2j * np.pi * np.array([lab["doppler_bin"] for _, lab in ls]) / D).mean())
                           * D / (2 * np.pi) % D)
                k = choose(windows, mr, md)
                for t, lab in ls:
                    q = windows[k]["frames"][t]
                    r0, d0 = int(round(lab["range_bin"])), int(round(lab["doppler_bin"])) % D
                    br1, bd1, br2, bd2 = q["box"]
                    lab["box"] = [int(np.clip(r0 + br1, 0, R - 1)), int(np.clip(d0 + bd1, 0, D - 1)),
                                  int(np.clip(r0 + br2, 0, R - 1)), int(np.clip(d0 + bd2, 0, D - 1))]
                    pastes.append((i * SEQ_LEN + t, k, t, r0, d0))
        for t in range(N_FRAMES - 1, SEQ_LEN):
            sample_idx.append(i * SEQ_LEN + t)
            keys.append(f"{source}/{i:05d}/{t:02d}")
            objs.append(_objects(o["labels"][t]))
        if i % 100 == 0:
            print(f"{source} {split}: {i}/{n_seq} sequences", flush=True)
    return rd, sample_idx, keys, objs, pastes


def paste(rd, pastes, windows, real_rd):
    """In place, on maps already in the set's normalised units."""
    w = taper()
    used = set()
    for f, k, t, r0, d0 in pastes:
        q = windows[k]["frames"][t]
        src = real_rd[q["rd"]][q["r"] - HR:q["r"] + HR + 1][:, np.arange(q["d"] - HD, q["d"] + HD + 1) % D]
        rows = np.arange(r0 - HR, r0 + HR + 1)
        ok = (rows >= 0) & (rows < R)
        cols = np.arange(d0 - HD, d0 + HD + 1) % D
        cur = rd[f][np.ix_(rows[ok], cols)]
        new = src[ok] - q["floor"] + float(np.median(cur))
        wk = w.copy()
        far = np.abs(np.arange(-HD, HD + 1)) >= 2                    # columns not within 1 cell of the peak
        for c in (np.arange(q["d"] - HD, q["d"] + HD + 1) % D, cols):  # source's and target's zero-Doppler columns
            static = np.minimum(np.abs(c - ZERO), D - np.abs(c - ZERO)) <= 1
            wk[:, static & far] = 0.0
        rd[f][np.ix_(rows[ok], cols)] = (1 - wk[ok]) * cur + wk[ok] * new
        used.add(k)
    return used


def build(source, force=False):
    """rd_synth.build for a step-5 source (same normalisation, file format and info.json fields), plus the paste."""
    out = OUT[source]
    md5 = hashlib.md5(b"".join(Path(p).read_bytes() for p in CODE)).hexdigest()
    info_p = out / "info.json"
    if info_p.exists() and not force and json.loads(info_p.read_text()).get("code_md5") == md5:
        return out
    out.mkdir(parents=True, exist_ok=True)
    mu_r, sd_r = real_input_stats()
    windows, real, wstats = (real_windows(PASTE[source]) if source in PASTE else (None, None, None))
    parts = {s: _split(source, s, windows) for s in ("train", "val")}
    mu_s, sd_s = float(parts["train"][0].mean()), float(parts["train"][0].std())
    info = {"source": source, "seq_len": SEQ_LEN, "code_md5": md5, "source_train_mean": mu_s,
            "source_train_std": sd_s, "real_train_input_mean": mu_r, "real_train_input_std": sd_r}
    if source in PASTE:
        info["real_windows"] = {**wstats, "usable": len(windows),
                                "instances_usable": len({(w["seq"], w["instance"]) for w in windows})}
    for split, (rd, sample_idx, keys, objs, pastes) in parts.items():
        rd = (rd - mu_s) / sd_s * sd_r + mu_r
        if source in PASTE:
            used = paste(rd, pastes, windows, real.rd)
            info[f"{split}_pasted_frames"] = len(pastes)
            info[f"{split}_real_windows_used"] = len(used)
            info[f"{split}_real_instances_used"] = len({(windows[k]["seq"], windows[k]["instance"]) for k in used})
        n_obj = np.array([len(o) for o in objs])
        flat = np.concatenate(objs) if n_obj.sum() else np.zeros((0, 5), np.int64)
        tmp = out / f"{split}.tmp.npz"
        np.savez(tmp, rd=rd.astype(np.float32), sample_idx=np.array(sample_idx), keys=np.array(keys),
                 n_obj=n_obj, objs=flat)
        tmp.rename(out / f"{split}.npz")
        info[f"{split}_samples"] = len(sample_idx)
        info[f"{split}_objects"] = int(n_obj.sum())
        info[f"{split}_frames_with_objects"] = float((n_obj > 0).mean())
        if len(flat):
            info[f"{split}_objects_by_class"] = np.bincount(flat[:, 0], minlength=3).tolist()
            info[f"{split}_median_box_size_by_class"] = {
                c: np.median(flat[flat[:, 0] == k][:, [3, 4]] - flat[flat[:, 0] == k][:, [1, 2]] + 1, 0).tolist()
                for k, c in enumerate(("pedestrian", "cyclist", "car")) if (flat[:, 0] == k).any()}
    info_p.write_text(json.dumps(info, indent=1))
    return out
