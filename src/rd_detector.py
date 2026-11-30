"""CenterNet-style RD detector (pre-registration: docs/notes/rd_gate_prereg.md).

Input: (B, 5, R, D) stack of consecutive RD frames (oldest first). Output at stride s (1 for the U-Net, 2 for
the ResNet-18 fallback): per-class centre heatmap (logits), object extent in cells (range, Doppler), sub-cell
centre offset. Training targets follow CenterNet (Zhou et al. 2019): a Gaussian peak per object at its centre
cell with the CenterNet radius for min IoU 0.7, penalty-reduced focal loss + 0.1 * L1(extent) + L1(offset).

Objects: (B, M, 5) [cls, r1, d1, r2, d2] inclusive boxes, cls = -1 for padding.
Detections: per frame (k, 8) [cls, score, r, d, r1, d1, r2, d2] (src/rd_metric.py).
"""
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.detector import _conv, _WrapPad, focal_loss

SIZE_W, OFF_W, MIN_OVERLAP = 0.1, 1.0, 0.7
warnings.filterwarnings("ignore", message="index_reduce")


def _head(w, out, bias=0.0):
    h = nn.Sequential(_WrapPad(), nn.Conv2d(w, w, 3), nn.SiLU(), nn.Conv2d(w, out, 1))
    h[-1].bias.data.fill_(bias)
    return h


class UNetBackbone(nn.Module):
    """The realness U-Net (src/detector.py blocks: circular in Doppler), full resolution output."""
    stride = 1

    def __init__(self, in_ch, w):
        super().__init__()
        self.out_ch = w
        self.enc1, self.enc2, self.enc3 = _conv(in_ch, w), _conv(w, 2 * w), _conv(2 * w, 4 * w)
        self.mid = _conv(4 * w, 4 * w)
        self.dec3, self.dec2, self.dec1 = _conv(8 * w, 2 * w), _conv(4 * w, w), _conv(2 * w, w)

    def forward(self, x):
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="nearest")
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        m = self.mid(F.avg_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([up(m, e3), e3], 1))
        d2 = self.dec2(torch.cat([up(d3, e2), e2], 1))
        return self.dec1(torch.cat([up(d2, e1), e1], 1))


class ResNet18Backbone(nn.Module):
    """Fallback (a): torchvision ResNet-18 (random init, 5 input channels), top-down decoder to stride 2."""
    stride = 2

    def __init__(self, in_ch, w=64):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=None)
        r.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)                  # /2, 64
        self.layers = nn.ModuleList([nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4])
        chans = [64, 64, 128, 256, 512]
        self.lat = nn.ModuleList([nn.Conv2d(c, w, 1) for c in chans])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(w, w, 3, padding=1), nn.GroupNorm(1, w), nn.SiLU())
                                     for _ in chans[:-1]])
        self.out_ch = w

    def forward(self, x):
        feats = [self.stem(x)]
        for layer in self.layers:
            feats.append(layer(feats[-1]))
        y = self.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="nearest") + self.lat[i](feats[i])
            y = self.smooth[i](y)
        return y


class CenterNetRD(nn.Module):
    def __init__(self, n_classes=3, in_frames=5, backbone="unet", width=64):
        super().__init__()
        self.n_classes = n_classes
        self.backbone = UNetBackbone(in_frames, width) if backbone == "unet" else ResNet18Backbone(in_frames)
        self.stride = self.backbone.stride
        w = self.backbone.out_ch
        self.heat = _head(w, n_classes, bias=-2.19)        # CenterNet prior 0.1
        self.size = _head(w, 2)
        self.off = _head(w, 2)

    def forward(self, x):
        f = self.backbone(x)
        return self.heat(f), self.size(f), self.off(f)


def gaussian_radius(h, w, min_overlap=MIN_OVERLAP):
    """CenterNet's radius (its reference implementation, tensors of box heights and widths in output cells)."""
    b1 = h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + torch.sqrt(b1 ** 2 - 4 * c1)) / 2
    b2 = 2 * (h + w)
    c2 = (1 - min_overlap) * w * h
    r2 = (b2 + torch.sqrt(b2 ** 2 - 16 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + torch.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return torch.minimum(torch.minimum(r1, r2), r3)


def targets(objects, n_classes, out_shape, stride):
    """Heatmaps (B, C, Ro, Do) and, per valid object, (batch, cls, row, col, extent(2), offset(2))."""
    B = objects.shape[0]
    Ro, Do = out_shape
    valid = objects[..., 0] >= 0
    b = torch.nonzero(valid, as_tuple=True)[0]
    o = objects[valid].float()
    cls = o[:, 0].long()
    c = torch.stack([(o[:, 1] + o[:, 3]) / 2, (o[:, 2] + o[:, 4]) / 2], 1) / stride
    ext = torch.stack([o[:, 3] - o[:, 1] + 1, o[:, 4] - o[:, 2] + 1], 1)
    ci = c.floor().long()
    ci[:, 0].clamp_(0, Ro - 1)
    ci[:, 1].clamp_(0, Do - 1)
    off = c - ci.float()
    heat = torch.zeros(B * n_classes, Ro, Do, device=objects.device)
    if len(b):
        rad = gaussian_radius(ext[:, 0] / stride, ext[:, 1] / stride).clamp_min(0).floor()
        sigma = (2 * rad + 1) / 6
        rr = torch.arange(Ro, device=objects.device).view(1, Ro, 1)
        dd = torch.arange(Do, device=objects.device).view(1, 1, Do)
        g = torch.exp(-((rr - ci[:, 0].view(-1, 1, 1)) ** 2 + (dd - ci[:, 1].view(-1, 1, 1)) ** 2)
                      / (2 * sigma.view(-1, 1, 1) ** 2))
        heat.index_reduce_(0, b * n_classes + cls, g, "amax", include_self=True)
    return heat.view(B, n_classes, Ro, Do), (b, cls, ci, ext, off)


def loss(model_out, objects, n_classes, stride):
    heat_logit, size, off = model_out
    heat, (b, cls, ci, ext, offt) = targets(objects, n_classes, heat_logit.shape[-2:], stride)
    l_heat = focal_loss(heat_logit, heat)
    if len(b):
        ps = size[b, :, ci[:, 0], ci[:, 1]].float()
        po = off[b, :, ci[:, 0], ci[:, 1]].float()
        l_size, l_off = F.l1_loss(ps, ext), F.l1_loss(po, offt)
    else:
        l_size = l_off = heat_logit.sum() * 0
    return l_heat + SIZE_W * l_size + OFF_W * l_off, (l_heat.item(), l_size.item(), l_off.item())


@torch.no_grad()
def decode(model_out, stride, top_k=50):
    """Per frame (k, 8) numpy detections: 3x3 peak picking (no wrap), top_k over all classes."""
    heat_logit, size, off = model_out
    p = torch.sigmoid(heat_logit.float())
    peaks = p * (p == F.max_pool2d(p, 3, 1, 1))
    B, C, Ro, Do = p.shape
    score, idx = peaks.view(B, -1).topk(min(top_k, C * Ro * Do))
    cls = idx // (Ro * Do)
    pix = idx % (Ro * Do)
    ri, di = pix // Do, pix % Do
    bi = torch.arange(B, device=p.device).view(-1, 1).expand_as(ri)
    o = off.float()[bi, :, ri, di]                    # (B, K, 2)
    e = size.float()[bi, :, ri, di].clamp_min(1.0)
    r = (ri.float() + o[..., 0]) * stride
    d = (di.float() + o[..., 1]) * stride
    half_r, half_d = (e[..., 0] - 1) / 2, (e[..., 1] - 1) / 2
    det = torch.stack([cls.float(), score, r, d, r - half_r, d - half_d, r + half_r, d + half_d], -1)
    return [x[x[:, 1] > 0].cpu().numpy() for x in det]
