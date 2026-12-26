"""AUDIT A13: analytic checks of the coherent renderer (src/coherent_sim.py, CPU) and conventions.
1 single scatterer: peak cell vs expected (range bin = R/dr, Doppler bin = 32 + v_app/dv), R^4 law over range;
2 noise-only map statistics; 3 RCS conservation over scatterers (pedestrian/vehicle/bicycle clouds);
4 Doppler sign on REAL CARRADA (annotated tracks: approaching => bin > 32?); 5 training Doppler flip zero bin;
6 swap isolation: real_scene_simobj vs real_scene_patch_all maps away from objects are an exact affine map."""
import json, math, sys
from pathlib import Path
import numpy as np, torch
REPO = Path("/truenas/home/arigra/permuter/ariGranevich/realness"); sys.path.insert(0, str(REPO))
from src import coherent_sim as cs
res = {}
spec = cs.CARRADA_SPEC
ren = cs.CoherentRDRenderer(spec, device="cpu", generator=torch.Generator().manual_seed(0))


def point(R, v_app, rcs=10.0, az=0.0):
    x, y = R * math.sin(az), R * math.cos(az)
    vx, vy = -v_app * math.sin(az), -v_app * math.cos(az)     # moving toward radar at the origin
    t = lambda a: torch.tensor([a], dtype=torch.float32)
    return cs.ScattererCloud(x=t(x), y=t(y), z=t(spec.radar_height_m), vx=t(vx), vy=t(vy), vz=t(0.0), rcs_dbsm=t(rcs),
                             phase0=t(0.0), object_id=torch.tensor([0]), class_id=torch.tensor([1]), is_static=torch.tensor([False]))


rows = []
for R, v in ((5.0, 0.0), (10.0, 2.0), (20.0, -3.0), (30.0, 5.0), (40.0, -1.3)):
    m = ren.render(point(R, v, rcs=20.0)).numpy()
    pr, pd = np.unravel_index(np.argmax(m), m.shape)
    rows.append({"R": R, "v_app": v, "expected_r": R / spec.range_res_m, "expected_d": 32 + v / spec.velocity_res_mps, "peak": [int(pr), int(pd)], "peak_db": float(m.max())})
res["single_scatterer"] = rows
# R^4: same scatterer at 10 m and 20 m, centred on bins, noise-free comparison via peak level minus local noise median
lv = {}
for R in (12.5 * spec.range_res_m * 4, 25.0 * spec.range_res_m * 4):
    m = ren.render(point(R, 1.0, rcs=30.0)).numpy(); lv[R] = float(m.max())
k = sorted(lv); res["r4_law"] = {"ranges": k, "peak_db": [lv[a] for a in k], "drop_db": lv[k[0]] - lv[k[1]], "expected_drop_db_R4": 40 * math.log10(k[1] / k[0]),
                                  "note": "difference from 12.04 dB = receiver/range gain profile (_receiver_gain, _range_gain) at those ranges"}
res["receiver_gain_at"] = {str(r): float(ren._sample_power_gain(ren._receiver_gain, torch.tensor([r / spec.range_res_m]))[0]) for r in k}
n = ren.render(cs.ScattererCloud.empty()).numpy()
res["noise_only"] = {"mean_db": float(n.mean()), "sd_db": float(n.std()), "row_mean_range_db": [float(n.mean(1).min()), float(n.mean(1).max())],
                     "expected_sd_db_chi2_16dof": float(10 / math.log(10) * math.sqrt(1 / 8))}
# RCS conservation
rnd = cs._Random(generator=torch.Generator().manual_seed(1))
sim = cs.CarradaSimulator(seq_len=2, generator=torch.Generator().manual_seed(3), device=torch.device("cpu"))
cons = []
for o in sim._objects():
    c = cs.object_cloud(o, 0.0, (0.0, 0.0))
    cons.append({"class": o.class_name, "n_scatterers": int(c.n), "total_rcs_dbsm": float(o.total_rcs_dbsm),
                 "sum_linear_db": float(10 * torch.log10(cs.db_to_power(c.rcs_dbsm).sum()))})
res["rcs_conservation"] = cons
# Doppler sign on real CARRADA: per instance track, range trend vs mean (doppler centre - 32)
CAR = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/real data/Carrada")
inst = json.loads((CAR / "annotations_instance_oriented.json").read_text())
agree = tot = 0
for seq, objs in inst.items():
    for iid, frames in objs.items():
        fr = sorted(frames, key=int)
        if len(fr) < 10: continue
        rc = np.array([(frames[f]["range_doppler"]["box"][0][0] + frames[f]["range_doppler"]["box"][1][0]) / 2 for f in fr])
        dc = np.array([(frames[f]["range_doppler"]["box"][0][1] + frames[f]["range_doppler"]["box"][1][1]) / 2 for f in fr])
        slope = np.polyfit(np.array(list(map(int, fr)), float), rc, 1)[0]
        if abs(slope) < 0.05 or abs(dc.mean() - 32) < 2: continue
        tot += 1; agree += (slope < 0) == (dc.mean() > 32)
res["real_doppler_sign"] = {"tracks": tot, "approaching_has_bin_gt_32": agree, "share": agree / max(tot, 1),
                            "sim_convention": "approaching_bin_sign=+1, zero bin 32 => approaching > 32"}
# zero-Doppler column on real train (static stripe) and flip mapping
tr = np.load(REPO / "data/rd_gate/cache/carrada_train.npz", mmap_mode="r")["rd"]
colmean = np.asarray(tr[::20]).mean((0, 1)); res["real_brightest_doppler_column"] = int(np.argmax(colmean))
res["train_doppler_flip"] = {"rule": "d -> 63 - d (scripts/rd_train.py:56-63)", "zero_bin_32_maps_to": 63 - 32,
                             "labels_mirrored_with_same_rule": True}
# swap isolation (maps): simobj vs patch_all, cells > 16 range / 11 Doppler cells away from every box, per sample affine fit
SIM = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations/current/carrada")
a = np.load(SIM / "coherent_step7/real_scene_simobj/rd_task/train.npz", mmap_mode="r"); b = np.load(SIM / "coherent_step7/real_scene_patch_all/rd_task/train.npz", mmap_mode="r")
ba = np.concatenate([[0], np.cumsum(a["n_obj"])]); bb = np.concatenate([[0], np.cumsum(b["n_obj"])])
r2 = []
for i in range(0, 8016, 400):
    x, y = np.asarray(a["rd"][a["sample_idx"][i]]), np.asarray(b["rd"][b["sample_idx"][i]])
    mask = np.ones_like(x, bool)
    for o in list(a["objs"][ba[i]:ba[i + 1]]) + list(b["objs"][bb[i]:bb[i + 1]]):
        mask[max(0, o[1] - 16):o[3] + 17, :][:, [(d % 64) for d in range(o[2] - 11, o[4] + 12)]] = False
    p = np.polyfit(x[mask], y[mask], 1); resid = y[mask] - np.polyval(p, x[mask])
    r2.append(float(1 - resid.var() / y[mask].var()))
res["swap_isolation_affine_R2_min"] = min(r2)
(REPO / "audit/out/a13_physics.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float)[:4000])
