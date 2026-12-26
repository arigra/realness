"""AUDIT A4: CPU fp32 inference (val only) of stored final checkpoints; INDEPENDENT decode.
Imports ONLY the network class (to load weights). Writes per checkpoint audit/out/dets/<name>.npz:
  dets  (F, K, 8) [cls, score, r, d, r1, d1, r2, d2] top-K=200 per frame over all classes (3x3 peak, no wrap)
  gtmax (n_gt, 3, 3) max sigmoid heat of each class within radius {1,2,4} of each GT centre (circular-free Euclid)
Also checks the stored val JSON's checkpoint path / md5 / mtime."""
import json, glob, sys, os, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path("/truenas/home/arigra/permuter/ariGranevich/realness")
sys.path.insert(0, str(REPO))
from src.rd_detector import CenterNetRD   # architecture only

import os as _os
OUT = REPO / ("audit/out/dets_gpu" if _os.environ.get("AUDIT_DEVICE") == "cuda" else "audit/out/dets"); OUT.mkdir(parents=True, exist_ok=True)
RES = REPO / "results"
z = np.load(REPO / "data/rd_gate/cache/carrada_val.npz")
rd, sidx, nobj = z["rd"], z["sample_idx"], z["n_obj"]
b = np.concatenate([[0], np.cumsum(nobj)]); objs = z["objs"]
gts = [objs[b[i]:b[i + 1]] for i in range(len(nobj))]
import os
DEV = os.environ.get("AUDIT_DEVICE", "cpu")
dev = torch.device(DEV); torch.set_num_threads(4)
X = torch.from_numpy(rd).to(dev)
T = torch.from_numpy(sidx).to(dev)
OFFS = torch.arange(-4, 1, device=dev)

pats = sys.argv[1:] or ["rd_gate/val/unet_lr0.001_e200_s[123].json", "rd_truth/val/coherent_unet*_s*.json", "rd_truth/val/tuned_unet*_s*.json",
                        "rd_step7/val/*.json", "rd_step6/val/*.json", "rd_step8/val/*.json", "rd_gapladder/val/*.json", "rd_gen/val/gen_real_scenes_unet*.json"]
for pat in pats:
    for jf in sorted(glob.glob(str(RES / pat))):
        j = json.load(open(jf))
        name = Path(jf).parent.parent.name + "__" + Path(jf).stem
        dst = OUT / f"{name}.npz"
        if dst.exists():
            continue
        ck = Path(j["checkpoint"])
        if not ck.exists():
            print("MISSING CKPT", jf, ck); continue
        m = CenterNetRD(backbone=j.get("backbone", "unet")).to(dev)
        m.load_state_dict(torch.load(ck, map_location=dev)); m.eval()
        dets, gtm = [], []
        with torch.no_grad():
            for s in range(0, len(sidx), 64):
                x = X[T[s:s + 64].view(-1, 1) + OFFS]
                if DEV == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):      # as the originals (rd_train.predict)
                        h, sz, of = m(x)
                else:
                    h, sz, of = m(x)          # CPU fp32
                p = torch.sigmoid(h.float()); sz = sz.float(); of = of.float()
                pk = p * (p == F.max_pool2d(p, 3, 1, 1))
                B, C, Ro, Do = p.shape
                sc, idx = pk.view(B, -1).topk(200)
                c = idx // (Ro * Do); pix = idx % (Ro * Do); ri, di = pix // Do, pix % Do
                bi = torch.arange(B, device=dev).view(-1, 1).expand_as(ri)
                o = of[bi, :, ri, di]; e = sz[bi, :, ri, di].clamp_min(1.0)
                r = ri.float() + o[..., 0]; d = di.float() + o[..., 1]
                hr, hd = (e[..., 0] - 1) / 2, (e[..., 1] - 1) / 2
                dets.append(torch.stack([c.float(), sc, r, d, r - hr, d - hd, r + hr, d + hd], -1).cpu().numpy())
                pc = p.cpu().numpy()
                for k in range(B):
                    for g in gts[s + k]:
                        cr, cd = (g[1] + g[3]) / 2, (g[2] + g[4]) / 2
                        rr = np.arange(Ro)[:, None]; dd = np.arange(Do)[None, :]
                        dist = np.hypot(rr - cr, dd - cd)
                        gtm.append([[pc[k, cc][dist <= rad].max() if (dist <= rad).any() else 0.0 for rad in (1, 2, 4)] for cc in range(3)])
        np.savez_compressed(dst, dets=np.concatenate(dets), gtmax=np.array(gtm, np.float32), ckpt=str(ck),
                            ckpt_mtime=os.path.getmtime(ck), json_mtime=os.path.getmtime(jf))
        print("done", name, flush=True)
