"""Phase A tests of src/coherent_diff.py (docs/notes/idea_physics_distillation.md). No training.

(1) reproduction: coherent_sim sequences (the coherent set's own seeds), with their objects, static clutter and
    noise recorded, re-rendered by coherent_diff; max |dB| difference, label and box agreement;
(2) gradients of a map loss and of soft labels w.r.t. range, azimuth, speed, heading, RCS, gait and rim phase;
(3) speed: 32 scenes x 5 frames, forward + backward (renderer alone, and renderer + the U-Net detector).
Writes results/rd_distill/phaseA.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import coherent_diff as cd          # noqa: E402
from src import coherent_sim as cs           # noqa: E402
from src.rd_synth import SEED0, make_simulator  # noqa: E402

DEV = torch.device("cuda")
OUT = Path("results/rd_distill/phaseA.json")


def record(seed):
    sim = make_simulator("coherent", seed)
    rec = {"noise": []}
    f_static, f_objects, f_noise = sim._static, sim._objects, sim.renderer._complex_noise

    def static():
        rec["static"] = f_static()
        return rec["static"]

    def objects():
        rec["objects"] = f_objects()
        return rec["objects"]

    def noise(*a, **k):
        z = f_noise(*a, **k)
        rec["noise"].append(z.clone())
        return z

    sim._static, sim._objects, sim.renderer._complex_noise = static, objects, noise
    out = sim.gen_sequence()
    return out, rec


def test_reproduction(n_seq=12):
    rows, worst = [], 0.0
    lab_ok = lab_n = box_ok = 0
    max_dr = max_dd = 0.0
    for i in range(n_seq):
        out, rec = record(SEED0["train"] + i)
        T = out["x"].shape[0]
        t = torch.arange(T, dtype=torch.float32, device=DEV) * cs.CARRADA_SPEC.frame_interval_s
        st = rec["static"]
        sg = cd.static_grid([{"x": st.x, "y": st.y, "z": st.z, "rcs": st.rcs_dbsm, "phase0": st.phase0}], DEV)
        o = cd.from_coherent(rec["objects"], 0, DEV)
        n1 = torch.stack(rec["noise"][0::2]).to(DEV)[None]
        n2 = torch.stack(rec["noise"][1::2]).to(DEV)[None]
        with torch.no_grad():
            m = cd.render(o, 1, t, sg, n1, n2)[0].cpu()
        diff = (m - out["x"].float()).abs()
        worst = max(worst, float(diff.max()))
        rows.append({"seq": i, "classes": out["classes"], "max_abs_db": float(diff.max()),
                     "p99_abs_db": float(diff.flatten().quantile(0.99))})
        if o.n:
            with torch.no_grad():
                lab = cd.labels(o, t)
            for tt in range(T):
                got = {int(rec["objects"][n].object_id): n for n in range(o.n) if bool(lab["exists"][n, tt])}
                ref = {int(l["id"]): l for l in out["labels"][tt]}
                lab_n += len(ref | {k: None for k in got})
                for k, l in ref.items():
                    if k in got:
                        n = got[k]
                        lab_ok += 1
                        max_dr = max(max_dr, abs(float(lab["range_bin"][n, tt]) - l["range_bin"]))
                        max_dd = max(max_dd, abs(float(lab["doppler_bin"][n, tt]) - l["doppler_bin"]))
                        box_ok += int([int(v) for v in lab["box"][n, tt].tolist()] == list(l["box"]))
    return {"sequences": n_seq, "frames": n_seq * 12, "max_abs_db": worst, "per_seq": rows,
            "labels_matched": lab_ok, "labels_total": lab_n, "boxes_identical": box_ok,
            "max_range_bin_diff": max_dr, "max_doppler_bin_diff": max_dd}


def scene_params(B, g, device, req=False):
    """B scenes, one object each, classes cycled; CarradaScenario default draws, polar parameters."""
    cls = torch.arange(B) % 3
    u = lambda lo, hi: torch.rand(B, generator=g) * (hi - lo) + lo
    spd = torch.where(cls == 0, u(0.5, 2.0), torch.where(cls == 1, u(2.5, 8.0), u(2.0, 11.0)))
    az = torch.deg2rad(u(-60, 60))
    p = {"r0": u(5, 40), "az0": az, "heading": az + math.pi + torch.randn(B, generator=g) * 0.12, "speed": spd,
         "rcs": torch.tensor([-4.0, 2.0, 10.0])[cls] + 4 * torch.randn(B, generator=g),
         "gait_phase": u(0, cd.TAU), "rim_phase": u(0, cd.TAU)}
    p = {k: v.to(device).requires_grad_(req) for k, v in p.items()}
    o = cd.Objects.polar(torch.arange(B, device=device), cls.to(device), p["r0"], p["az0"], p["heading"], p["speed"],
                         p["rcs"], p["gait_phase"], p["rim_phase"], (torch.rand(B, cd.K, generator=g) * cd.TAU).to(device),
                         (2.5 * torch.randn(B, cd.K, generator=g)).to(device))
    return o, p


def static_clouds(B, g):
    out = []
    for _ in range(B):
        n, area = 900, 60.0 * 49.5 / 900
        x, y = torch.rand(n, generator=g) * 60 - 30, torch.rand(n, generator=g) * 49.5 + 0.5
        out.append({"x": x, "y": y, "z": torch.zeros(n), "phase0": torch.rand(n, generator=g) * cd.TAU,
                    "rcs": -25 + 10 * math.log10(area) + 6 * torch.randn(n, generator=g)})
    return out


def test_gradients():
    g = torch.Generator().manual_seed(1)
    B, T = 6, 5
    t = torch.arange(T, dtype=torch.float32, device=DEV) * 0.1
    o, p = scene_params(B, g, DEV, req=True)
    noise = cd.adc_noise((B, T, cd.C_CH, cd.R, cd.D), generator=torch.Generator(DEV).manual_seed(2), device=DEV)
    m = cd.render(o, B, t, None, noise)
    w = torch.randn(m.shape, generator=torch.Generator(DEV).manual_seed(3), device=DEV)
    (m * w).mean().backward()
    res = {"map_loss": {k: [float(v) for v in p[k].grad] for k in p}}
    for k in p:
        p[k].grad = None
    o, p = scene_params(B, torch.Generator().manual_seed(1), DEV, req=True)
    lab = cd.labels(o, t, tau_db=1.0)
    heat = cd.soft_heatmap(o, lab, B)
    (heat * torch.randn(heat.shape, generator=torch.Generator(DEV).manual_seed(4), device=DEV)).sum().backward()
    res["soft_heatmap"] = {k: [float(v) for v in p[k].grad] for k in p}
    res["classes"] = (torch.arange(B) % 3).tolist()
    res["finite"] = all(math.isfinite(v) for d in (res["map_loss"], res["soft_heatmap"]) for l in d.values() for v in l)
    return res


def test_speed(B=32, T=5, reps=5):
    from src.rd_detector import CenterNet, loss
    g = torch.Generator().manual_seed(5)
    t = torch.arange(T, dtype=torch.float32, device=DEV) * 0.1
    torch.cuda.synchronize()
    a = time.time()
    sg = cd.static_grid(static_clouds(B, g), DEV)
    torch.cuda.synchronize()
    t_static = time.time() - a
    noise = cd.adc_noise((B, T, cd.C_CH, cd.R, cd.D), generator=torch.Generator(DEV).manual_seed(6), device=DEV)
    net = CenterNet(in_frames=T).to(DEV)
    out = {"static_grid_s": t_static}
    for name, with_det in (("renderer", False), ("renderer+detector", True)):
        times = []
        for r in range(reps + 1):
            o, p = scene_params(B, g, DEV, req=True)
            torch.cuda.synchronize()
            a = time.time()
            m = cd.render(o, B, t, sg, noise)
            if with_det:
                lab = cd.labels(o, t, tau_db=1.0)
                x = (m - m.mean()) / m.std()
                heat_logit, size, off = net(x)
                heat = cd.soft_heatmap(o, lab, B)[:, -1]
                l = torch.nn.functional.binary_cross_entropy_with_logits(heat_logit, heat)
            else:
                l = m.mean()
            l.backward()
            torch.cuda.synchronize()
            if r:
                times.append(time.time() - a)
        out[name + "_s"] = sum(times) / len(times)
    out["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    out["gpu"] = torch.cuda.get_device_name()
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["repro", "grad", "speed"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for w, fn in (("repro", test_reproduction), ("grad", test_gradients), ("speed", test_speed)):
        if w in which:
            res[w] = fn()
            print(w, json.dumps({k: v for k, v in res[w].items() if k != "per_seq"}, indent=1), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
