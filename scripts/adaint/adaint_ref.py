"""Reference implementation of AdaInt's FiveK-sRGB LUT generator, in plain PyTorch.

AdaInt (Yang et al., CVPR 2022, https://github.com/imcharlesy/AdaInt, Apache-2.0)
predicts, from a 256x256 copy of a photo, a 33^3 colour lookup table plus the
per-channel positions of its 33 lattice points. The official code needs
mmediting/mmcv and a compiled CUDA/C++ extension; this file re-implements only
what inference needs:

  * the "tpami" backbone (5 x conv3x3/stride 2 -> LeakyReLU(0.2) -> InstanceNorm,
    the last without norm), AdaptiveAvgPool2d(2) -> 512 features;
  * the LUT generator (3 rank weights -> linear combination of 3 basis LUTs);
  * the AdaInt module (softmax intervals -> cumsum -> vertices with a leading 0);
  * `ailut_apply`, a numpy port of `ailut_transform_3d_cpu_forward_impl`.

Maple runs the same network in Rust (maple-export/src/adaint.rs); this file is the
oracle its parity test was generated from (`make_fixture.py`).

Checkpoints are loaded with ``torch.load(weights_only=True)`` - they are pickles
from the internet, and the weights-only loader refuses anything but tensors.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = 33  # lattice points per axis


class Block(nn.Sequential):
    def __init__(self, cin, cout, norm):
        layers = [nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.LeakyReLU(0.2)]
        if norm:
            layers.append(nn.InstanceNorm2d(cout, affine=True))
        super().__init__(*layers)


class AdaIntFiveK(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            Block(3, 16, True), Block(16, 32, True), Block(32, 64, True),
            Block(64, 128, True), Block(128, 128, False))
        self.weights_generator = nn.Linear(512, 3)
        self.basis_luts_bank = nn.Linear(3, 3 * D ** 3, bias=False)
        self.intervals_generator = nn.Linear(512, 3 * (D - 1))

    @classmethod
    def load(cls, path: str) -> "AdaIntFiveK":
        sd = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        m = cls()
        mine = {}
        for k, v in sd.items():
            if k.startswith("backbone."):
                mine[k] = v
            elif k.startswith("lut_generator."):
                mine[k.removeprefix("lut_generator.")] = v
            elif k.startswith("adaint."):
                mine[k.removeprefix("adaint.")] = v
        m.load_state_dict(mine, strict=True)
        return m.eval()

    def features(self, x256: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x256)                      # (1,128,8,8)
        return F.adaptive_avg_pool2d(f, 2).flatten(1)  # (1,512), c-major

    @torch.no_grad()
    def forward(self, x256: torch.Tensor):
        """x256: (1,3,256,256) sRGB in 0..1 -> (lut (3,D,D,D) [c][b][g][r], vertices (3,D))."""
        codes = self.features(x256)
        w = self.weights_generator(codes)
        lut = self.basis_luts_bank(w).view(3, D, D, D)
        iv = self.intervals_generator(codes).view(3, D - 1).softmax(-1)
        vertices = F.pad(iv.cumsum(-1), (1, 0), "constant", 0)
        return lut, vertices


def analysis_input(rgb_u8: np.ndarray) -> np.ndarray:
    """Area-average to 256x256 (aspect squashed, as AdaInt trains), 0..1, (3,256,256).

    Mirrors maple-export `adaint::analysis_input`: output pixel (i, j) averages the
    source block [floor(i*W/256), max(floor((i+1)*W/256), floor(i*W/256)+1)).
    """
    h, w, _ = rgb_u8.shape
    out = np.empty((256, 256, 3), np.float32)
    xs = [(i * w // 256, max((i + 1) * w // 256, i * w // 256 + 1)) for i in range(256)]
    ys = [(j * h // 256, max((j + 1) * h // 256, j * h // 256 + 1)) for j in range(256)]
    src = rgb_u8.astype(np.float64)
    for j, (y0, y1) in enumerate(ys):
        rows = src[y0:y1]
        for i, (x0, x1) in enumerate(xs):
            out[j, i] = rows[:, x0:x1].mean(axis=(0, 1)) / 255.0
    return out.transpose(2, 0, 1).copy()


def ailut_apply(rgb: np.ndarray, lut: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """rgb (H,W,3) float 0..1 -> (H,W,3). Port of ailut_transform_3d_cpu_forward_impl."""
    eps = 1e-10
    idx, frac = [], []
    for c in range(3):
        v = rgb[..., c]
        anc = vertices[c]
        # lower_bound: first k with anc[k] >= v, minus one, clamped to [0, D-2]
        k = np.searchsorted(anc, v, side="left") - 1
        k = np.clip(k, 0, D - 2)
        a0, a1 = anc[k], anc[k + 1]
        idx.append(k)
        frac.append((v - a0) / (a1 - a0 + eps))
    r, g, b = idx
    rd, gd, bd = frac
    out = np.zeros_like(rgb, dtype=np.float64)
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = ((rd if dr else 1 - rd) * (gd if dg else 1 - gd) * (bd if db else 1 - bd))
                for c in range(3):
                    out[..., c] += w * lut[c, b + db, g + dg, r + dr]
    return out.astype(np.float32)
