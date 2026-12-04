"""The FID Inception network (TF 2015-12-05 Inception, as used by the reference FID implementations), written on
torchvision's Inception3 with the FID graph's pooling differences:
- InceptionA, InceptionC, InceptionE_1: average pooling without counting the padding;
- InceptionE_2 (Mixed_7c): max pooling in the pool branch.
Weights: the standard FID weight file pt_inception-2015-12-05-6726825d.pth (torch hub cache). Output: the
2048-d pool3 features. Input: (B, 3, H, W) in [0, 1]; resized to 299 x 299 (bilinear) and mapped to [-1, 1].
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.models.inception import Inception3, InceptionA, InceptionC, InceptionE

WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth"


class _A(InceptionA):
    def _forward(self, x):
        b5 = self.branch5x5_2(self.branch5x5_1(x))
        b3 = self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x)))
        bp = self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False))
        return [self.branch1x1(x), b5, b3, bp]


class _C(InceptionC):
    def _forward(self, x):
        b7 = self.branch7x7_3(self.branch7x7_2(self.branch7x7_1(x)))
        bd = x
        for k in range(1, 6):
            bd = getattr(self, f"branch7x7dbl_{k}")(bd)
        bp = self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False))
        return [self.branch1x1(x), b7, bd, bp]


class _E(InceptionE):
    max_pool = False

    def _forward(self, x):
        b3 = self.branch3x3_1(x)
        b3 = torch.cat([self.branch3x3_2a(b3), self.branch3x3_2b(b3)], 1)
        bd = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
        bd = torch.cat([self.branch3x3dbl_3a(bd), self.branch3x3dbl_3b(bd)], 1)
        pool = F.max_pool2d(x, 3, 1, 1) if self.max_pool else F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        return [self.branch1x1(x), b3, bd, self.branch_pool(pool)]


class _E2(_E):
    max_pool = True


class FIDInception(torch.nn.Module):
    def __init__(self, weights=WEIGHTS):
        super().__init__()
        net = Inception3(num_classes=1008, aux_logits=False, init_weights=False, transform_input=False)
        net.Mixed_5b, net.Mixed_5c, net.Mixed_5d = _A(192, 32), _A(256, 64), _A(288, 64)
        net.Mixed_6b, net.Mixed_6c, net.Mixed_6d, net.Mixed_6e = _C(768, 128), _C(768, 160), _C(768, 160), _C(768, 192)
        net.Mixed_7b, net.Mixed_7c = _E(1280), _E2(2048)
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net = net.eval()

    def forward(self, x, logits=False):
        n = self.net
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False) * 2 - 1
        x = n.Conv2d_2b_3x3(n.Conv2d_2a_3x3(n.Conv2d_1a_3x3(x)))
        x = F.max_pool2d(x, 3, 2)
        x = n.Conv2d_4a_3x3(n.Conv2d_3b_1x1(x))
        x = F.max_pool2d(x, 3, 2)
        for b in ("5b", "5c", "5d", "6a", "6b", "6c", "6d", "6e", "7a", "7b", "7c"):
            x = getattr(n, f"Mixed_{b}")(x)
        f = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return n.fc(f) if logits else f
