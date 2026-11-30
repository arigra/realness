"""Dump TMVA-Net's RD probabilities (official MVRSS code path) for the RD yardstick.

Runs in benchmarks/.venv (torch 2.1 + mvrss). Model: benchmarks/runs/carrada/final_model.pt (epoch 300, the
checkpoint already evaluated on test with mIoU). For each split it writes, under data/rd_gate/tmvanet/:
  <split>_probs.npy  float16 (N, 4, 256, 64) softmax of the RD head
  <split>_mask.npy   uint8   (N, 256, 64)    argmax of MVRSS's dense RD mask (for checks only)
  <split>_keys.json  "seq/frame" per row, in MVRSS order (frame t of each 5-frame window)
With --mvrss-val it also runs MVRSS's own Tester on validation and saves its RD/RA mIoU to
results/rd_gate/tmvanet_mvrss_val.json (independent reference for the dump).
Objects and scores are made later, in the realness env (src/rd_yardstick.py, scripts/rd_eval.py); the test
dump is not scored here.

    benchmarks/.venv/bin/python scripts/rd_yardstick_tmvanet.py --splits val test --mvrss-val
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mvrss.learners.tester import Tester
from mvrss.loaders.dataloaders import CarradaDataset, SequenceCarradaDataset
from mvrss.loaders.dataset import Carrada
from mvrss.models import TMVANet
from mvrss.utils.functions import get_transformations, normalize
from mvrss.utils.paths import Paths

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmarks"
OUT = REPO / "data" / "rd_gate" / "tmvanet"
SPLITS = {"val": "Validation", "test": "Test"}


def load_model(cfg):
    net = TMVANet(n_classes=cfg["nb_classes"], n_frames=cfg["nb_input_channels"])
    net.load_state_dict(torch.load(BENCH / "runs" / "carrada" / "final_model.pt", map_location="cpu"))
    return net.cuda().eval()


@torch.no_grad()
def dump(net, cfg, split):
    paths = Paths().get()
    data = Carrada().get(SPLITS[split])
    tf = get_transformations(cfg["transformations"].split(","), split="test", sizes=(cfg["w_size"], cfg["h_size"]))
    probs, masks, keys = [], [], []
    for seq_name, frames in data.items():
        seq = [(f,) for f in frames]          # what MVRSS's sequence DataLoader (batch 1) hands to CarradaDataset
        ds = CarradaDataset(seq, cfg["annot_type"], paths["carrada"] / seq_name, cfg["process_signal"],
                            cfg["nb_input_channels"], tf, add_temp=True)
        keys += [f"{seq_name}/{f[0]}" for f in ds.dataset]
        for fr in DataLoader(ds, shuffle=False, batch_size=cfg["batch_size"], num_workers=4):
            rd = normalize(fr["rd_matrix"].cuda().float(), "range_doppler", norm_type=cfg["norm_type"])
            ra = normalize(fr["ra_matrix"].cuda().float(), "range_angle", norm_type=cfg["norm_type"])
            ad = normalize(fr["ad_matrix"].cuda().float(), "angle_doppler", norm_type=cfg["norm_type"])
            rd_out, _ = net(rd, ra, ad)
            probs.append(torch.softmax(rd_out.float(), 1).cpu().numpy().astype(np.float16))
            masks.append(fr["rd_mask"].argmax(1).numpy().astype(np.uint8))
        print(f"{split} {seq_name}: {len(keys)} frames", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"{split}_probs.npy", np.concatenate(probs))
    np.save(OUT / f"{split}_mask.npy", np.concatenate(masks))
    (OUT / f"{split}_keys.json").write_text(json.dumps(keys))


def mvrss_val(net, cfg):
    tester = Tester(cfg)
    tester.set_annot_type(cfg["annot_type"])
    loader = DataLoader(SequenceCarradaDataset(Carrada().get("Validation")), batch_size=1, shuffle=False,
                        num_workers=0)
    res = tester.predict(net, loader, add_temp=True)
    out = {"rd_miou": res["range_doppler"]["miou"], "rd_miou_by_class": res["range_doppler"]["miou_by_class"],
           "ra_miou": res["range_angle"]["miou"], "model": "benchmarks/runs/carrada/final_model.pt",
           "split": "Validation", "code": "MVRSS Tester.predict"}
    p = REPO / "results" / "rd_gate" / "tmvanet_mvrss_val.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    print(out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--mvrss-val", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((BENCH / "runs" / "carrada" / "tmvanet.json").read_text())
    torch.manual_seed(0)
    net = load_model(cfg)
    for s in a.splits:
        dump(net, cfg, s)
    if a.mvrss_val:
        mvrss_val(net, cfg)


if __name__ == "__main__":
    main()
