"""Realism scores of every synthetic CARRADA set against the REAL TRAINING split only (never val or test)
(docs/notes/rd_swap_prereg.md, "Realism scores"). Per set, on the training samples the detector sees (the RD-task
cache: maps normalised to the real input's mean/std; sample = frames t-4..t, its last frame t for image metrics):

1. FID / KID, Inception (src/fid_inception.py): the last frame mapped to [0, 1] with the real training split's
   0.5 / 99.9 percentiles (clipped), copied to 3 channels; 2048-d pool3 features.
2. FID / KID, radar features: the real-trained gate detector (seed 1, final.pt), its U-Net bottleneck (`mid`,
   256 channels, 1/8 resolution) on the 5-frame sample, global average pooled.
   KID: unbiased MMD^2, cubic polynomial kernel, 100 random subsets of 1,000 per side (mean and SD).
3. Domain classifier, real vs synthetic: a small CNN (4 strided conv blocks, 32-64-128-128, GroupNorm, SiLU,
   global pool, linear) on the 5-frame sample, trained 3,000 steps (batch 64, half real half synthetic, AdamW lr 1e-3,
   wd 1e-4, seed 0). Fit on 2/3 of the sequences of each side (real: 12 of the 18 training sequences; synthetic:
   sequences 0..667, blobs: its copies of the same 12 real sequences), held out: the rest. Reported on the held-out
   samples: AUC and balanced accuracy (threshold 0.5). Chance = 0.5.
4. The earlier realism score (docs/notes/2026-11-01-realness-score.md, src/measures.py; texture batched on the GPU,
   same formulas, checked against src/measures.texture): texture (per frame) and
   contrast / label agreement (per labelled object, label = box centre) measures; distance per measure =
   Wasserstein-1 to the real training split / real SD; group distance = mean over its measures; score = the sum of
   the three group distances (the unfitted 'sum' score). Higher = less real.
Reference rows: real-vs-real, the real training split cut into two halves by sequence (9 + 9), for every score.

    python scripts/rd_realism.py [--sets coherent,tuned,...]     -> results/rd_realism/<set>.json, summary.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy import linalg
from scipy.stats import wasserstein_distance
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import rd_engine, rd_engine2, rd_reverse, rd_swaps, rd_synth  # noqa: E402
from src.measures import GROUPS, MEASURES, objects  # noqa: E402
from src.rd_detector import CenterNetRD  # noqa: E402
from src.rd_tasks import N_FRAMES, RDSplit  # noqa: E402

OUT = REPO / "results" / "rd_realism"
SETS = (["coherent", "tuned", "spec", "blobs"] + list(rd_swaps.OUT) + list(rd_reverse.OUT))
GATE = REPO / "data/rd_gate/runs/unet_lr0.001_e200_s1/final.pt"
dev = torch.device("cuda")


# ------------------------------------------------------------------ data
class Pool:
    """Training samples of one set: frames (on the GPU), sample end index, boxes, sequence id per sample."""

    def __init__(self, split, seq_of_sample):
        self.rd = torch.from_numpy(split.rd).to(dev)
        self.t = torch.from_numpy(np.asarray(split.sample_idx)).to(dev)
        self.objects = split.objects
        self.seq = np.asarray(seq_of_sample)
        self.offsets = torch.arange(-N_FRAMES + 1, 1, device=dev)

    def subset(self, mask):
        p = object.__new__(Pool)
        p.rd, p.offsets = self.rd, self.offsets
        idx = np.nonzero(mask)[0]
        p.t, p.objects, p.seq = self.t[torch.from_numpy(idx).to(dev)], [self.objects[i] for i in idx], self.seq[idx]
        return p

    def __len__(self):
        return len(self.t)

    def stacks(self, idx):
        return self.rd[self.t[idx].view(-1, 1) + self.offsets]

    def last(self, idx):
        return self.rd[self.t[idx]]


def real_pool():
    s = RDSplit("carrada", "train")
    return Pool(s, [str(k).split("/")[0] for k in s.keys])


def synthetic_pool(name):
    mod = next((m for m in (rd_reverse, rd_swaps, rd_engine, rd_engine2) if name in m.OUT), rd_synth)
    s = mod.RDCache(name, "train")
    seq = [str(k).split("/")[1] for k in s.keys]           # "<source>/<seq>/<t>" (blobs: "blobs/<real seq>/<frame>")
    return Pool(s, seq)


# ------------------------------------------------------------------ features and distances
@torch.no_grad()
def inception_features(pool, net, lo, hi, batch=200):
    out = []
    for a in range(0, len(pool), batch):
        idx = torch.arange(a, min(a + batch, len(pool)), device=dev)
        x = ((pool.last(idx) - lo) / (hi - lo)).clamp(0, 1)[:, None].expand(-1, 3, -1, -1)
        out.append(net(x).double().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def radar_features(pool, model, batch=128):
    feats, grab = [], {}
    h = model.backbone.mid.register_forward_hook(lambda m, i, o: grab.__setitem__("f", o))
    for a in range(0, len(pool), batch):
        idx = torch.arange(a, min(a + batch, len(pool)), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(pool.stacks(idx))
        feats.append(grab["f"].float().mean((2, 3)).double().cpu())
    h.remove()
    return torch.cat(feats).numpy()


def fid(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        eps = np.eye(len(s1)) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean.real))


def kid(a, b, n_sub=100, size=1000, seed=0):
    g = np.random.default_rng(seed)
    d = a.shape[1]
    m = min(size, len(a), len(b))
    vals = []
    for _ in range(n_sub):
        x, y = a[g.choice(len(a), m, replace=False)], b[g.choice(len(b), m, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


# ------------------------------------------------------------------ domain classifier
class DomainCNN(nn.Module):
    def __init__(self, in_ch=N_FRAMES):
        super().__init__()
        layers, c = [], in_ch
        for w in (32, 64, 128, 128):
            layers += [nn.Conv2d(c, w, 3, 2, 1), nn.GroupNorm(8, w), nn.SiLU(), nn.Conv2d(w, w, 3, 1, 1),
                       nn.GroupNorm(8, w), nn.SiLU()]
            c = w
        self.f = nn.Sequential(*layers)
        self.head = nn.Linear(c, 1)

    def forward(self, x):
        return self.head(self.f(x).mean((2, 3))).squeeze(1)


def fold(pool, held_frac=1 / 3):
    """Held-out mask by sequence: the last third of the sorted sequence ids."""
    seqs = sorted(set(pool.seq))
    held = set(seqs[len(seqs) - round(len(seqs) * held_frac):])
    return np.array([s in held for s in pool.seq])


def domain_classifier(real, syn, real_held, syn_held, steps=3000, batch=64, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    model = DomainCNN().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    r_fit, s_fit = np.nonzero(~real_held)[0], np.nonzero(~syn_held)[0]
    half = batch // 2
    model.train()
    for _ in range(steps):
        ri = torch.from_numpy(r_fit[torch.randint(len(r_fit), (half,), generator=g).numpy()]).to(dev)
        si = torch.from_numpy(s_fit[torch.randint(len(s_fit), (half,), generator=g).numpy()]).to(dev)
        x = torch.cat([real.stacks(ri), syn.stacks(si)])
        y = torch.cat([torch.zeros(half, device=dev), torch.ones(half, device=dev)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(model(x).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()

    @torch.no_grad()
    def probs(pool, idx):
        out = []
        for a in range(0, len(idx), 256):
            i = torch.from_numpy(idx[a:a + 256]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(torch.sigmoid(model(pool.stacks(i)).float()).cpu())
        return torch.cat(out).numpy()

    pr, ps = probs(real, np.nonzero(real_held)[0]), probs(syn, np.nonzero(syn_held)[0])
    y = np.r_[np.zeros(len(pr)), np.ones(len(ps))]
    p = np.r_[pr, ps]
    return {"auc": float(roc_auc_score(y, p)),
            "balanced_accuracy": float(((pr < 0.5).mean() + (ps >= 0.5).mean()) / 2),
            "held_out_real": int(len(pr)), "held_out_synthetic": int(len(ps)), "final_train_loss": float(loss)}


# ------------------------------------------------------------------ the earlier realism score
def _box_b(z, k):
    """src/measures.py _box on a batch (B, R, D)."""
    if k == 0:
        return z
    p = F.pad(z[:, None], (k, k, 0, 0), mode="circular")
    p = F.pad(p, (0, 0, k, k), mode="replicate")
    return F.avg_pool2d(p, 2 * k + 1, stride=1)[:, 0]


@torch.no_grad()
def texture_batch(z):
    """src/measures.py texture() on a batch of frames (B, R, D), same formulas; per-frame values."""
    out = {}
    for s0, s1, name in ((0, 1, "spread1"), (1, 2, "spread2"), (2, 4, "spread4"), (4, 8, "spread8")):
        out[name] = (_box_b(z, s0) - _box_b(z, s1)).flatten(1).std(1)
    res = z - _box_b(z, 1)
    var = (res ** 2).flatten(1).mean(1)
    out["corr_range"] = (res[:, :-1] * res[:, 1:]).flatten(1).mean(1) / var
    out["corr_doppler"] = (res * torch.roll(res, 1, 2)).flatten(1).mean(1) / var
    return {k: v.cpu().numpy() for k, v in out.items()}


def measures(pool, batch=512):
    vals = {m: [] for m in MEASURES}
    for a in range(0, len(pool), batch):
        idx = torch.arange(a, min(a + batch, len(pool)), device=dev)
        for k, v in texture_batch(pool.last(idx).float()).items():
            vals[k] += v.tolist()
    for i in range(len(pool)):
        o = pool.objects[i]
        if not len(o):
            continue
        z = pool.rd[pool.t[i]].float().cpu()
        labels = [((b[1] + b[3]) / 2, (b[2] + b[4]) / 2) for b in o]
        for ob in objects(z, labels):
            for k, v in ob.items():
                vals[k].append(v)
    return {k: np.asarray(v) for k, v in vals.items()}


def earlier_score(sim, real):
    d = {m: float(wasserstein_distance(sim[m], real[m]) / (real[m].std() + 1e-12)) for m in MEASURES}
    groups = {g: float(np.mean([d[m] for m in ms])) for g, ms in GROUPS.items()}
    return {"measures": d, "groups": groups, "score_sum": float(sum(groups.values()))}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--steps", type=int, default=3000, help="domain classifier steps (smoke tests: fewer)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    real = real_pool()
    frames = real.rd[real.t].float()
    lo, hi = (float(v) for v in np.quantile(frames.flatten()[::16].cpu().numpy(), (0.005, 0.999)))
    from src.fid_inception import FIDInception
    inc = FIDInception().to(dev)
    cfg = yaml.safe_load((REPO / "configs/rd_gate.yaml").read_text())
    det = CenterNetRD(3, cfg["model"]["in_frames"], "unet", cfg["model"]["width"]).to(dev).eval()
    det.load_state_dict(torch.load(GATE, map_location=dev, weights_only=True))
    real_held = fold(real)
    ref = {"inception": inception_features(real, inc, lo, hi), "radar": radar_features(real, det)}
    real_m = measures(real)
    print(f"real reference ready ({len(real)} samples, {time.time() - t0:.0f}s); scale [{lo:.4f}, {hi:.4f}]",
          flush=True)

    def score(name, pool, ref_feats, ref_m, ref_pool, ref_held, syn_held):
        r = {"set": name, "n": len(pool), "reference": "real CARRADA train", "image_scale": [lo, hi]}
        f_inc, f_rad = inception_features(pool, inc, lo, hi), radar_features(pool, det)
        r["fid_inception"], r["fid_radar"] = fid(f_inc, ref_feats["inception"]), fid(f_rad, ref_feats["radar"])
        r["kid_inception"], r["kid_radar"] = kid(f_inc, ref_feats["inception"]), kid(f_rad, ref_feats["radar"])
        r["domain_classifier"] = domain_classifier(ref_pool, pool, ref_held, syn_held, steps=a.steps)
        r["earlier_realism"] = earlier_score(measures(pool), ref_m)
        return r

    # real vs real: two halves by sequence (the reference side is half A; its classifier uses half A / half B)
    p = out / "real_halves.json"
    if not p.exists():
        seqs = sorted(set(real.seq))
        a_mask = np.array([s in set(seqs[0::2]) for s in real.seq])
        A, B = real.subset(a_mask), real.subset(~a_mask)
        refA = {"inception": inception_features(A, inc, lo, hi), "radar": radar_features(A, det)}
        r = score("real half B vs real half A", B, refA, measures(A), A, fold(A), fold(B))
        r["reference"] = "real CARRADA train, half A (9 sequences)"
        p.write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if k != "earlier_realism"}), flush=True)
    for name in a.sets.split(","):
        p = out / f"{name}.json"
        if p.exists():
            continue
        pool = synthetic_pool(name)
        syn_held = fold(pool)
        r = score(name, pool, ref, real_m, real, real_held, syn_held)
        p.write_text(json.dumps(r, indent=1))
        print(name, f"{time.time() - t0:.0f}s", json.dumps({k: r[k] for k in ("fid_inception", "fid_radar",
                                                                          "kid_inception", "kid_radar")}),
              r["domain_classifier"]["auc"], r["earlier_realism"]["score_sum"], flush=True)
        del pool
        torch.cuda.empty_cache()
    rows = {}
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        if "fid_inception" not in r:                       # summary.json, vs_truth.json
            continue
        rows[f.stem] = {"fid_inception": r["fid_inception"], "kid_inception": r["kid_inception"][0],
                        "fid_radar": r["fid_radar"], "kid_radar": r["kid_radar"][0],
                        "domain_auc": r["domain_classifier"]["auc"],
                        "domain_balanced_accuracy": r["domain_classifier"]["balanced_accuracy"],
                        "earlier_realism_sum": r["earlier_realism"]["score_sum"]}
    (out / "summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
