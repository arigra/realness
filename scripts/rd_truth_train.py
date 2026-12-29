"""Step 2, CARRADA truth runs: train the gate's detector on synthetic data only (docs/notes/rd_truth_prereg.md).

The recipe is the one the gate selected from its grid: backbone, lr and epochs are read from
results/rd_gate/selected.json at start (the job first re-runs `rd_gate_report.py select`, which checks it against
the grid results); everything else from configs/rd_gate.yaml. The training loop is the gate's
(scripts/rd_train.py, unchanged; its functions are imported) with the training set swapped for a synthetic one
(src/rd_synth.py). No real map is used in training.

Every checkpoint (each 10%) is scored on the REAL CARRADA validation split (results/rd_truth/runs/<name>/curve.jsonl,
plus the synthetic val set for monitoring); the final checkpoint is the run's result:
results/rd_truth/val/<name>.json. The test split is never loaded here.

    python scripts/rd_truth_train.py --source coherent --seed 1
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.rd_train import GPUData, doppler_flip, lr_at, score, wandb_run  # noqa: E402
from src.rd_detector import CenterNetRD, loss as rd_loss  # noqa: E402
from src.rd_synth import OUT, RDCache, build  # noqa: E402
from src.rd_tasks import RDSplit  # noqa: E402

RUNS = REPO / "data" / "rd_truth" / "runs"
RESULTS = REPO / "results" / "rd_truth"
SOURCES = tuple(OUT)


def per_class(s):
    """Per-class primary (centre AP averaged over radii 1/2/4), for the printout."""
    return "  ".join(f"{c} {sum(s[f'centre_ap@{q}/{c}'] for q in (1, 2, 4)) / 3:.3f}"
                     for c in ("pedestrian", "cyclist", "car"))


def recipe():
    sel = json.loads((REPO / "results" / "rd_gate" / "selected.json").read_text())
    return sel["backbone"], float(sel["lr"]), int(sel["epochs"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=SOURCES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cfg", default=str(REPO / "configs" / "rd_gate.yaml"))
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps, save nothing")
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.cfg).read_text())
    tc, mc = cfg["train"], cfg["model"]
    backbone, lr, epochs = recipe()
    name = f"{a.source}_{backbone}_lr{lr:g}_e{epochs}_s{a.seed}"
    check = bool(a.max_steps)
    run_dir = RUNS / ("checks" if check else "") / name
    res_dir = RESULTS / ("checks" if check else "runs") / name
    final_json = RESULTS / "val" / f"{name}.json"
    if not check and (run_dir / "final.pt").exists() and final_json.exists():
        print(f"{name}: already complete ({final_json})")
        return
    for d in (run_dir, res_dir, final_json.parent):
        d.mkdir(parents=True, exist_ok=True)

    build(a.source)                                   # no-op if the synthetic set is current
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    train = GPUData(RDCache(a.source, "train"), dev)
    sim_val = GPUData(RDCache(a.source, "val"), dev)
    real_val = GPUData(RDSplit("carrada", "val"), dev)
    classes = real_val.split.classes
    model = CenterNetRD(len(classes), mc["in_frames"], backbone, mc["width"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tc["weight_decay"])
    bs = min(tc["batch_size"], train.n)
    steps_per_epoch = train.n // bs
    total = epochs * steps_per_epoch
    every = max(1, total // tc["checkpoints"])
    step = 0
    resume = run_dir / "resume.pt"
    if resume.exists() and not check:
        s = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
        torch.set_rng_state(s["rng"].cpu())
        torch.cuda.set_rng_state(s["cuda_rng"].cpu())
        print(f"resumed at step {step} of {total}", flush=True)
    print(f"{name}: {train.n} synthetic train samples ({a.source}), batch {bs}, {steps_per_epoch} steps/epoch, "
          f"{total} steps, checkpoint every {every}; recipe from results/rd_gate/selected.json: "
          f"{backbone} lr {lr:g} epochs {epochs}", flush=True)
    wb = None if check else wandb_run(f"truth_{name}", dict(cfg, source=a.source, lr=lr, epochs=epochs, seed=a.seed,
                                                            backbone=backbone), not a.no_wandb)

    amp = torch.bfloat16 if tc["amp"] == "bf16" else torch.float32
    model.train()
    t0, last = time.time(), time.time()
    while step < total:
        epoch, pos = divmod(step, steps_per_epoch)
        g = torch.Generator().manual_seed(a.seed * 100003 + epoch)
        perm = torch.randperm(train.n, generator=g)[: steps_per_epoch * bs].view(steps_per_epoch, bs)
        for i in range(pos, steps_per_epoch):
            x, obj = train.batch(perm[i].to(dev))
            x, obj = doppler_flip(x, obj, torch.rand(bs, device=dev) < tc["doppler_flip"])
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, lr, tc["warmup_frac"])
            with torch.autocast("cuda", dtype=amp):
                out = model(x)
            l, parts = rd_loss(out, obj, len(classes), model.stride)
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            step += 1
            if step % 50 == 0 or step == total:
                print(f"step {step}/{total} epoch {epoch} loss {l.item():.4f} heat {parts[0]:.4f} "
                      f"size {parts[1]:.3f} off {parts[2]:.3f} lr {opt.param_groups[0]['lr']:.2e} "
                      f"{(time.time() - last) / 50:.3f}s/step", flush=True)
                last = time.time()
                if wb:
                    wb.log({"loss": l.item(), "loss/heat": parts[0], "loss/size": parts[1], "loss/off": parts[2],
                            "lr": opt.param_groups[0]["lr"], "epoch": epoch}, step=step)
            if check and step >= a.max_steps:
                el = time.time() - t0
                s = score(model, real_val, cfg["eval"]["top_k"], classes)
                print(f"smoke: {step} steps in {el:.1f}s = {el / step:.3f} s/step -> full run "
                      f"{el / step * total / 3600:.2f} h; real val primary {s['primary']:.4f}", flush=True)
                return
            if step % every == 0 or step == total:
                k = round(100 * step / total)
                torch.save(model.state_dict(), run_dir / f"ckpt_{k:03d}.pt")
                s_real = score(model, real_val, cfg["eval"]["top_k"], classes)
                s_sim = score(model, sim_val, cfg["eval"]["top_k"], classes)
                rec = {"step": step, "pct": k, "real_val": s_real, "synthetic_val_monitor": s_sim}
                with open(res_dir / "curve.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"checkpoint {k}%: REAL val primary {s_real['primary']:.4f} box@0.3 {s_real['box_ap@0.3']:.4f}"
                      f" | {per_class(s_real)} | synthetic val primary {s_sim['primary']:.4f}", flush=True)
                if wb:
                    wb.log({**{f"real_val/{q}": v for q, v in s_real.items() if isinstance(v, float)},
                            **{f"synthetic_val/{q}": v for q, v in s_sim.items() if isinstance(v, float)}}, step=step)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()},
                           run_dir / "resume.tmp")
                os.replace(run_dir / "resume.tmp", resume)
    torch.save(model.state_dict(), run_dir / "final.pt")
    s_real = score(model, real_val, cfg["eval"]["top_k"], classes)
    s_sim = score(model, sim_val, cfg["eval"]["top_k"], classes)
    info = json.loads((OUT[a.source] / "info.json").read_text())
    out = {"name": name, "source": a.source, "split": "real CARRADA val", "backbone": backbone, "lr": lr,
           "epochs": epochs, "seed": a.seed, "steps": total, "checkpoint": str(run_dir / "final.pt"),
           "synthetic_set_md5": info.get("code_md5"), **s_real,
           "synthetic_val_monitor_primary": s_sim["primary"]}
    final_json.write_text(json.dumps(out, indent=1))
    print(f"final (real val): primary {s_real['primary']:.4f} box@0.3 {s_real['box_ap@0.3']:.4f} | "
          f"{per_class(s_real)}", flush=True)
    if wb:
        wb.summary.update({f"final_real_val/{q}": v for q, v in s_real.items() if isinstance(v, float)})
        wb.finish()


if __name__ == "__main__":
    main()
