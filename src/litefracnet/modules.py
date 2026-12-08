"""LiteFracNet modules, re-implemented from the paper (Chen, Wang & Lu 2026, Applied Sciences 16(15):7484).

The authors released no code. Every module follows the paper's equations (Sections 3.3-3.6) and the wiring of its
Figure 2; where the paper is silent, the choice below follows the cited source block and is marked "ASSUMPTION".
Full list of assumptions: notes/22_STAGE1_PLAN_AND_KAGGLE_GUIDE.md.

  C3-CFormer  ConvFormer token mixer (MetaFormer, Yu et al. 2024) + convolutional GLU (TransNeXt, Shi 2024) in C3
  C2Mona      Mona adapter (Yin et al., CVPR 2025) in the C2PSA-style split/transform/merge block
  SPDConv     space-to-depth + stride-1 convolution (Sunkara & Luo, ECML 2022)
  CSPOmniKernel  OmniKernel (Cui et al., AAAI 2024) on a channel part, the rest as identity
  MFM         modulation fusion: per-channel softmax weights over the inputs instead of Concat (Eqs. 20-23)
  FEDHead     per-level 1x1 conv + GroupNorm, one shared 3x3 conv + GroupNorm, shared cls/reg convs,
              learnable scale per level on the regression output (Eqs. 24-27); DFL decoding as YOLO11
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect


# ---------------------------------------------------------------- shared helpers
class LayerNorm2d(nn.Module):
    """LayerNorm over channels of a (B, C, H, W) tensor."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ChannelScale(nn.Module):
    """Learnable per-channel scale (the residual scaling factors beta of Eqs. 1-2)."""

    def __init__(self, c: int, init: float = 1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.full((c,), float(init)))

    def forward(self, x):
        return x * self.scale[:, None, None]


class StarReLU(nn.Module):
    """s * relu(x)^2 + b (MetaFormer's activation for the ConvFormer token mixer)."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.8944))
        self.bias = nn.Parameter(torch.tensor(-0.4472))

    def forward(self, x):
        return self.scale * F.relu(x) ** 2 + self.bias


# ---------------------------------------------------------------- A: C3-CFormer
class SepConv(nn.Module):
    """ConvFormer token mixer: 1x1 expand -> StarReLU -> depth-wise k x k -> 1x1 project (MetaFormer SepConv)."""

    def __init__(self, c: int, expansion: int = 2, k: int = 7):  # ASSUMPTION: MetaFormer defaults (x2, 7x7)
        super().__init__()
        h = c * expansion
        self.pw1 = nn.Conv2d(c, h, 1, bias=False)
        self.act = StarReLU()
        self.dw = nn.Conv2d(h, h, k, padding=k // 2, groups=h, bias=False)
        self.pw2 = nn.Conv2d(h, c, 1, bias=False)

    def forward(self, x):
        return self.pw2(self.dw(self.act(self.pw1(x))))


class CGLU(nn.Module):
    """Convolutional gated linear unit (Eq. 3): Conv(GELU(DWConv3x3(Conv(X)_1)) * Conv(X)_2)."""

    def __init__(self, c: int, ratio: float = 2.0):  # ASSUMPTION: hidden = 2/3 * ratio * c (TransNeXt rule)
        super().__init__()
        h = max(int(2 * ratio * c / 3), 8)
        self.fc1 = nn.Conv2d(c, 2 * h, 1)
        self.dw = nn.Conv2d(h, h, 3, padding=1, groups=h)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(h, c, 1)

    def forward(self, x):
        a, v = self.fc1(x).chunk(2, dim=1)
        return self.fc2(self.act(self.dw(a)) * v)


class CFormerBlock(nn.Module):
    """Eqs. 1-2: X_mid = SepConv(Norm(X)) + beta1 * X ; X_out = CGLU(Norm(X_mid)) + beta2 * X_mid."""

    def __init__(self, c: int, mlp_ratio: float = 4.0):  # ASSUMPTION: MetaFormer MLP ratio 4
        super().__init__()
        self.norm1, self.mixer, self.beta1 = LayerNorm2d(c), SepConv(c), ChannelScale(c)
        self.norm2, self.mlp, self.beta2 = LayerNorm2d(c), CGLU(c, mlp_ratio), ChannelScale(c)

    def forward(self, x):
        x = self.mixer(self.norm1(x)) + self.beta1(x)
        return self.mlp(self.norm2(x)) + self.beta2(x)


class C3CFormer(nn.Module):
    """C3 residual aggregation with CFormer blocks in place of the bottlenecks (Section 3.3, Figure 3)."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1, self.cv2 = Conv(c1, c_, 1, 1), Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*(CFormerBlock(c_) for _ in range(n)))
        self.cv3 = Conv(2 * c_, c2, 1)

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


# ---------------------------------------------------------------- B: C2Mona
class Mona(nn.Module):
    """Mona adapter, Eqs. 10-16: scaled LayerNorm, down-projection, depth-wise 3/5/7 average with residual, 1x1 conv
    with residual, GELU, up-projection, outer residual."""

    def __init__(self, c: int, inner: int | None = None):
        super().__init__()
        d = inner or max(c // 2, 16)  # ASSUMPTION: down-projection to c/2 (paper: C/S, S not given)
        self.norm = LayerNorm2d(c)
        self.s1 = nn.Parameter(torch.full((c,), 1e-6))  # Mona's initial values
        self.s2 = nn.Parameter(torch.ones(c))
        self.down = nn.Conv2d(c, d, 1)
        self.dw = nn.ModuleList(nn.Conv2d(d, d, k, padding=k // 2, groups=d) for k in (3, 5, 7))
        self.pw = nn.Conv2d(d, d, 1)
        self.act = nn.GELU()
        self.up = nn.Conv2d(d, c, 1)

    def forward(self, x):
        xn = self.s1[:, None, None] * self.norm(x) + self.s2[:, None, None] * x
        p = self.down(xn)
        u = p + sum(conv(p) for conv in self.dw) / 3.0
        z = u + self.pw(u)
        return x + self.up(self.act(z))


class C2Mona(nn.Module):
    """Eqs. 5-9: Y = Conv(Concat(Y1, M_n(...M_1(Y2)))), with [Y1, Y2] = Split(Conv(X)) (C2PSA layout)."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        super().__init__()
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)
        self.m = nn.Sequential(*(Mona(self.c) for _ in range(n)))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        return self.cv2(torch.cat((a, self.m(b)), 1))


# ---------------------------------------------------------------- C: OFPN parts
class SPDConv(nn.Module):
    """Eq. 17: space-to-depth (scale 2) then a stride-1 convolution."""

    def __init__(self, c1: int, c2: int, k: int = 3):  # ASSUMPTION: 3x3 (SPD-Conv paper)
        super().__init__()
        self.conv = Conv(4 * c1, c2, k, 1)

    def forward(self, x):
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
        return self.conv(x)


def _fft_abs_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """|IFFT(a * FFT(b))| in float32 (cuFFT in half precision needs power-of-two sizes; 80 x 80 is not)."""
    with torch.autocast(device_type=b.device.type, enabled=False):
        out = torch.fft.ifft2(a.float() * torch.fft.fft2(b.float(), norm="backward"), dim=(-2, -1), norm="backward")
        return torch.abs(out)


class FSAM(nn.Module):
    """Frequency-spatial attention: 1x1 convolutions modulate the spectrum (OKNet's FGM)."""

    def __init__(self, c: int):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 1)
        self.c2 = nn.Conv2d(c, c, 1)
        self.alpha = nn.Parameter(torch.zeros(c, 1, 1))
        self.beta = nn.Parameter(torch.ones(c, 1, 1))

    def forward(self, x):
        out = _fft_abs_product(self.c1(x), self.c2(x)).to(x.dtype)
        return out * self.alpha + x * self.beta


class OmniKernel(nn.Module):
    """Large-kernel branch (31x31, 1x31, 31x1 depth-wise), local branch (1x1 depth-wise) and global branch
    (DCAM: frequency-channel then spatial-channel attention, Eqs. 18-19; FSAM), summed with the input."""

    def __init__(self, c: int, k: int = 31):
        super().__init__()
        p = k // 2
        self.inp = nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU())
        self.out = nn.Conv2d(c, c, 1)
        self.dw_1k = nn.Conv2d(c, c, (1, k), padding=(0, p), groups=c)
        self.dw_k1 = nn.Conv2d(c, c, (k, 1), padding=(p, 0), groups=c)
        self.dw_kk = nn.Conv2d(c, c, k, padding=p, groups=c)
        self.dw_11 = nn.Conv2d(c, c, 1, groups=c)
        self.fca = nn.Conv2d(c, c, 1)
        self.sca = nn.Conv2d(c, c, 1)
        self.fsam = FSAM(c)
        self.act = nn.ReLU()

    def forward(self, x):
        o = self.inp(x)
        w = self.fca(F.adaptive_avg_pool2d(o, 1))
        with torch.autocast(device_type=o.device.type, enabled=False):  # Eq. 18 in float32
            x_fca = torch.abs(torch.fft.ifft2(w.float() * torch.fft.fft2(o.float(), norm="backward"),
                                              dim=(-2, -1), norm="backward"))
        x_fca = x_fca.to(o.dtype)
        x_sca = self.fsam(self.sca(F.adaptive_avg_pool2d(x_fca, 1)) * x_fca)  # Eq. 19, then FSAM
        o = x + self.dw_1k(o) + self.dw_k1(o) + self.dw_kk(o) + self.dw_11(o) + x_sca
        return self.out(self.act(o))


class CSPOmniKernel(nn.Module):
    """Section 3.5.2: one channel part through OmniKernel, the rest as identity, concatenated and fused."""

    def __init__(self, c: int, e: float = 0.25):  # ASSUMPTION: a quarter of the channels (OKNet-in-YOLO practice)
        super().__init__()
        self.ck = int(c * e)
        self.cv1 = Conv(c, c, 1)
        self.cv2 = Conv(c, c, 1)
        self.m = OmniKernel(self.ck)

    def forward(self, x):
        a, b = self.cv1(x).split((self.ck, x.shape[1] - self.ck), 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class MFM(nn.Module):
    """Eqs. 20-23: f_i = Conv_i(x_i); attn = Softmax_i(MLP(AvgPool(sum_i f_i))); out = sum_i attn_i * f_i."""

    def __init__(self, inc: list[int], dim: int, reduction: int = 8):
        super().__init__()
        self.n = len(inc)
        d = max(dim // reduction, 4)
        self.proj = nn.ModuleList(Conv(c, dim, 1) if c != dim else nn.Identity() for c in inc)
        self.mlp = nn.Sequential(nn.Conv2d(dim, d, 1, bias=False), nn.ReLU(), nn.Conv2d(d, dim * self.n, 1, bias=False))

    def forward(self, xs):
        f = torch.stack([p(x) for p, x in zip(self.proj, xs)], 1)  # (B, n, C, H, W)
        b, n, c = f.shape[:3]
        attn = self.mlp(F.adaptive_avg_pool2d(f.sum(1), 1)).view(b, n, c, 1, 1).softmax(1)
        return (f * attn).sum(1)


# ---------------------------------------------------------------- D: FED-Head
class ConvGN(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 1, groups: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, padding=k // 2, bias=False)
        self.gn = nn.GroupNorm(groups, c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


class Scale(nn.Module):
    def __init__(self, init: float = 1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(init)))

    def forward(self, x):
        return x * self.scale


class FEDHead(Detect):
    """Eqs. 24-27. Same outputs as YOLO11's Detect (DFL boxes + class scores), so loss and decoding are unchanged."""

    hidc = 64  # ASSUMPTION: common width (paper: "a unified channel dimension", value not given)

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()):
        super().__init__(nc, reg_max, False, ch)
        h = self.hidc
        self.proj = nn.ModuleList(ConvGN(c, h, 1) for c in ch)  # Eq. 24
        self.share = ConvGN(h, h, 3)  # Eq. 25, weights shared by P3-P5
        self.reg = nn.Conv2d(h, 4 * self.reg_max, 1)  # Eq. 27
        self.cls = nn.Conv2d(h, self.nc, 1)  # Eq. 26
        self.scale = nn.ModuleList(Scale(1.0) for _ in ch)  # Conv-Scale, one per level
        # cv2 / cv3 keep Detect's interface (forward passes them to forward_head); they hold the shared convs
        self.cv2 = nn.ModuleList(nn.Sequential(self.reg) for _ in ch)
        self.cv3 = nn.ModuleList(nn.Sequential(self.cls) for _ in ch)

    def forward_head(self, x, box_head=None, cls_head=None):
        if box_head is None or cls_head is None:
            return {}
        bs = x[0].shape[0]
        boxes, scores = [], []
        for i in range(self.nl):
            f = self.share(self.proj[i](x[i]))
            boxes.append(self.scale[i](self.reg(f)).view(bs, 4 * self.reg_max, -1))
            scores.append(self.cls(f).view(bs, self.nc, -1))
        return {"boxes": torch.cat(boxes, -1), "scores": torch.cat(scores, -1), "feats": x}

    def bias_init(self):
        self.reg.bias.data[:] = 2.0  # as Detect in Ultralytics 8.4.220
        s = float(self.stride[self.nl // 2]) if float(self.stride.max()) > 0 else 16.0
        self.cls.bias.data[: self.nc] = math.log(5 / self.nc / (640 / s) ** 2)  # one shared classifier: middle stride
