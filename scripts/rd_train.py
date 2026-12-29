"""Train the RD CenterNet with the pre-registered recipe (configs/rd_gate.yaml); safe to resume.

Fixed number of epochs, no early stopping; the final checkpoint is the model. A model checkpoint is kept at
every 10% of training (ckpt_010.pt ... ckpt_100.pt = final.pt) and val scores at each are logged for curves
only (results/rd_gate/runs/<name>/val_curve.jsonl); the model's val score (selection, gate) is the final
one: results/rd_gate/val/<name>.json. The test split is never touched here.

    python scripts/rd_train.py --lr 1e-3 --epochs 100 --seed 0
    python scripts/rd_train.py --lr 1e-3 --epochs 1 --overfit 64 --no-wandb     # checks
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.rd_detector import CenterNetRD, decode, loss as rd_loss  # noqa: E402
from src.rd_metric import evaluate  # noqa: E402
from src.rd_tasks import RDSplit, N_DOPPLER, N_FRAMES  # noqa: E402

RUNS = REPO / "data" / "rd_gate" / "runs"
RESULTS = REPO / "results" / "rd_gate"


def run_name(backbone, lr, epochs, seed):
    return f"{backbone}_lr{lr:g}_e{epochs}_s{seed}"


class GPUData:
    """A split on the GPU: frames, sample -> frame t index, padded objects."""

    def __init__(self, split, device, limit=None):
        # limit: overfit check, the first `limit` samples that contain objects
        keep = np.arange(len(split)) if limit is None else \
            np.array([i for i, o in enumerate(split.objects) if len(o)][:limit])
        self.split = split
        self.rd = torch.from_numpy(split.rd).to(device)
        self.t = torch.from_numpy(split.sample_idx[keep]).to(device)
        self.obj = torch.from_numpy(split.padded_objects()[keep]).to(device)
        self.gts = [split.objects[i] for i in keep]
        self.n = len(keep)
        self.offsets = torch.arange(-N_FRAMES + 1, 1, device=device)

    def batch(self, idx):
        return self.rd[self.t[idx].view(-1, 1) + self.offsets], self.obj[idx]


def doppler_flip(x, obj, mask):
    x = torch.where(mask.view(-1, 1, 1, 1), x.flip(-1), x)
    o = obj.clone()
    m = mask.view(-1, 1) & (obj[..., 0] >= 0)
    o[..., 2] = torch.where(m, N_DOPPLER - 1 - obj[..., 4], obj[..., 2])
    o[..., 4] = torch.where(m, N_DOPPLER - 1 - obj[..., 2], obj[..., 4])
    return x, o


@torch.no_grad()
def predict(model, data, top_k, batch=64, amp=torch.bfloat16):
    model.eval()
    dets = []
    for s in range(0, data.n, batch):
        x, _ = data.batch(torch.arange(s, min(s + batch, data.n), device=data.t.device))
        with torch.autocast("cuda", dtype=amp):
            out = model(x)
        dets += decode(out, model.stride, top_k)
    model.train()
    return dets


def score(model, data, top_k, classes):
    return evaluate(predict(model, data, top_k), data.gts, classes)


def lr_at(step, total, base, warm_frac):
    warm = max(1, int(warm_frac * total))
    if step < warm:
        return base * (step + 1) / warm
    return base * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def wandb_run(name, cfg, enabled):
    if not enabled or os.environ.get("WANDB_MODE") == "disabled":
        return None
    import urllib.error
    import urllib.request
    try:
        urllib.request.urlopen("https://api.wandb.ai/", timeout=15)
    except urllib.error.HTTPError:
        pass
    except Exception as e:  # dead proxy: wandb.init would retry forever
        print(f"W&B not reachable ({type(e).__name__}); logging offline", flush=True)
        os.environ["WANDB_MODE"] = "offline"
    import wandb
    try:
        return wandb.init(project=os.environ.get("WANDB_PROJECT", "realness-rd-gate"), id=name, name=name,
                          resume="allow", config=cfg)
    except Exception as e:  # e.g. CommError: init timed out (killed job 25625); the run's own files hold everything
        print(f"W&B init failed ({type(e).__name__}); training without it", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(REPO / "configs" / "rd_gate.yaml"))
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--overfit", type=int, default=0, help="train and score on the first N train samples with objects")
    ap.add_argument("--max-steps", type=int, default=0, help="timing smoke: stop after N steps, save nothing")
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.cfg).read_text())
    tc, mc = cfg["train"], cfg["model"]
    backbone = a.backbone or mc["backbone"]
    name = run_name(backbone, a.lr, a.epochs, a.seed) + (f"_overfit{a.overfit}" if a.overfit else "")
    check = bool(a.overfit or a.max_steps)
    run_dir = (RUNS / "checks" if check else RUNS) / name
    res_dir = RESULTS / ("checks" if check else "runs") / name
    final_json = (res_dir if check else RESULTS / "val") / f"{name}.json"
    if not a.max_steps and (run_dir / "final.pt").exists() and final_json.exists():
        print(f"{name}: already complete ({final_json})")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    final_json.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    train = GPUData(RDSplit(cfg["dataset"], "train"), dev, limit=a.overfit or None)
    val = train if a.overfit else GPUData(RDSplit(cfg["dataset"], "val"), dev)
    classes = train.split.classes
    model = CenterNetRD(len(classes), mc["in_frames"], backbone, mc["width"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=tc["weight_decay"])
    bs = min(tc["batch_size"], train.n)
    steps_per_epoch = train.n // bs
    total = a.epochs * steps_per_epoch
    every = max(1, total // tc["checkpoints"])
    step = 0
    resume = run_dir / "resume.pt"
    if resume.exists() and not a.max_steps:
        s = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
        torch.set_rng_state(s["rng"].cpu())
        torch.cuda.set_rng_state(s["cuda_rng"].cpu())
        print(f"resumed at step {step} of {total}", flush=True)
    print(f"{name}: {train.n} train samples, batch {bs}, {steps_per_epoch} steps/epoch, {total} steps, "
          f"checkpoint every {every}; {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params", flush=True)
    wb = None if check else wandb_run(name, dict(cfg, lr=a.lr, epochs=a.epochs, seed=a.seed, backbone=backbone),
                                      not a.no_wandb)

    amp = torch.bfloat16 if tc["amp"] == "bf16" else torch.float32
    model.train()
    t0, last = time.time(), time.time()
    while step < total:
        epoch, pos = divmod(step, steps_per_epoch)
        g = torch.Generator().manual_seed(a.seed * 100003 + epoch)   # same order after a resume
        perm = torch.randperm(train.n, generator=g)[: steps_per_epoch * bs].view(steps_per_epoch, bs)
        for i in range(pos, steps_per_epoch):
            x, obj = train.batch(perm[i].to(dev))
            x, obj = doppler_flip(x, obj, torch.rand(bs, device=dev) < tc["doppler_flip"])
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, a.lr, tc["warmup_frac"])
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
            if a.max_steps and step >= a.max_steps:
                el = time.time() - t0
                print(f"timing: {step} steps in {el:.1f}s = {el / step:.3f} s/step -> full run "
                      f"{el / step * total / 3600:.2f} h (+ checkpoint evals)", flush=True)
                return
            if step % every == 0 or step == total:
                k = round(100 * step / total)
                torch.save(model.state_dict(), run_dir / f"ckpt_{k:03d}.pt")
                s = score(model, val, cfg["eval"]["top_k"], classes)
                rec = {"step": step, "pct": k, **s}
                with open(res_dir / "val_curve.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"checkpoint {k}%: val primary {s['primary']:.4f} box@0.3 {s['box_ap@0.3']:.4f}", flush=True)
                if wb:
                    wb.log({f"val/{key}": v for key, v in s.items() if isinstance(v, float)}, step=step)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()},
                           run_dir / "resume.tmp")
                os.replace(run_dir / "resume.tmp", resume)
        # end of epoch
    torch.save(model.state_dict(), run_dir / "final.pt")
    s = score(model, val, cfg["eval"]["top_k"], classes)
    out = {"name": name, "split": "train(overfit)" if a.overfit else "val", "backbone": backbone, "lr": a.lr,
           "epochs": a.epochs, "seed": a.seed, "steps": total, "checkpoint": str(run_dir / "final.pt"), **s}
    final_json.write_text(json.dumps(out, indent=1))
    print(f"final: {json.dumps({k: v for k, v in out.items() if 'ap' in k and '/' not in k})}", flush=True)
    if wb:
        wb.summary.update({f"final_val/{k}": v for k, v in s.items() if isinstance(v, float)})
        wb.finish()


if __name__ == "__main__":
    main()
