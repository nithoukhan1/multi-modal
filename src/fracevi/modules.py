"""FracEvi-YOLO modules (see notes/13_FRACEVI_YOLO_COMPLETE_PLAN.md).

A  ASKBottleneck  — anisotropic selective-kernel block: 4 depthwise large strip kernels (horizontal, vertical,
                    diagonal 45 deg, diagonal 135 deg) + per-pixel softmax selection over the 4 orientations.
D  EvidenceHead   — predicts a 1-channel fracture-evidence logit map from a feature map.
B  EGF            — evidence-guided gated fusion; drop-in replacement for Ultralytics Concat (same output channels).
C  QualityNet     — distribution-guided localisation quality from DFL box distributions (GFLv2-style).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DWConvBN(nn.Module):
    def __init__(self, c, k, act=True):
        super().__init__()
        kh, kw = (k, k) if isinstance(k, int) else k
        self.conv = nn.Conv2d(c, c, (kh, kw), padding=(kh // 2, kw // 2), groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class _DiagDWConv(nn.Module):
    """Depthwise k x k conv whose kernel is restricted to the main (45 deg) or anti (135 deg) diagonal."""

    def __init__(self, c, k, anti: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c, 1, k, k))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        eye = torch.eye(k)
        self.register_buffer("mask", (eye.flip(1) if anti else eye).view(1, 1, k, k), persistent=False)
        self.k, self.c = k, c
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        w = self.weight * self.mask.to(self.weight.dtype)
        return self.bn(F.conv2d(x, w.to(x.dtype), padding=self.k // 2, groups=self.c))


class ASKBottleneck(nn.Module):
    """Residual block: x + Proj( sum_i w_i * U_i ), U_i = oriented strip responses, w = softmax over orientations."""

    def __init__(self, c: int, k: int = 11):
        super().__init__()
        self.local = _DWConvBN(c, 3)
        self.branches = nn.ModuleList([
            _DWConvBN(c, (1, k), act=False),   # horizontal
            _DWConvBN(c, (k, 1), act=False),   # vertical
            _DiagDWConv(c, k, anti=False),     # 45 deg
            _DiagDWConv(c, k, anti=True),      # 135 deg
        ])
        self.select = nn.Conv2d(8, 4, 7, padding=3)
        nn.init.zeros_(self.select.weight)
        nn.init.zeros_(self.select.bias)  # uniform orientation weights at initialisation
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.last_weights = None  # (B,4,H,W) orientation weights, kept for visualisation

    def forward(self, x):
        u0 = self.local(x)
        us = [b(u0) for b in self.branches]
        desc = torch.cat([t for u in us for t in (u.mean(1, keepdim=True), u.amax(1, keepdim=True))], 1)
        w = torch.softmax(self.select(desc), dim=1)
        self.last_weights = w.detach()
        mix = sum(w[:, i:i + 1] * us[i] for i in range(4))
        return x + self.proj(mix)


class EvidenceHead(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        h = max(16, c // 2)
        self.net = nn.Sequential(nn.Conv2d(c, h, 3, padding=1), nn.SiLU(), nn.Conv2d(h, 1, 1))
        nn.init.constant_(self.net[-1].bias, -4.6)  # start near "no evidence"

    def forward(self, x):
        if self.training:
            return self.net(x)
        # inference: run in fp32 so a half-precision model cannot overflow (sum over 9*c products)
        c1, c2 = self.net[0], self.net[2]
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = F.silu(F.conv2d(x.float(), c1.weight.float(), c1.bias.float(), padding=1))
            return F.conv2d(h, c2.weight.float(), c2.bias.float())


class EGF(nn.Module):
    """Evidence-guided gated fusion. Same interface as Ultralytics Concat (list of 2 tensors, dim 1).

    out = Concat[ a * (0.5 + g_a), b * (0.5 + g_b) ],  [g_a, g_b] = sigmoid(Conv3x3([mean_c a, mean_c b, E]))
    The gate conv is zero-initialised, so the module starts as an exact Concat.
    `evidence` (B,1,H',W', probabilities) is set by the model before this layer runs; if absent, E = 0.
    """

    def __init__(self, dimension: int = 1):
        super().__init__()
        self.d = dimension
        self.gate = nn.Conv2d(3, 2, 3, padding=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.evidence = None
        self.last_gate = None

    def forward(self, x):
        a, b = x
        e = self.evidence
        if e is None:
            e = a.new_zeros(a.shape[0], 1, *a.shape[2:])
        elif e.shape[2:] != a.shape[2:]:
            e = F.adaptive_max_pool2d(e, a.shape[2:]) if e.shape[2] > a.shape[2] else \
                F.interpolate(e, size=a.shape[2:], mode="bilinear", align_corners=False)
        g = torch.sigmoid(self.gate(torch.cat([a.mean(1, keepdim=True), b.mean(1, keepdim=True), e.to(a.dtype)], 1)))
        self.last_gate = g.detach()
        self.evidence = None  # consumed
        return torch.cat([a * (0.5 + g[:, :1]), b * (0.5 + g[:, 1:])], self.d)


class QualityNet(nn.Module):
    """Localisation quality from DFL distributions: per side top-k probabilities + mean -> MLP -> logit."""

    def __init__(self, reg_max: int = 16, k: int = 4, hidden: int = 32):
        super().__init__()
        self.reg_max, self.k = reg_max, k
        self.net = nn.Sequential(nn.Conv1d(4 * (k + 1), hidden, 1), nn.SiLU(), nn.Conv1d(hidden, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 4.0)  # quality ~0.98 at start: scores unchanged initially

    def forward(self, boxes: torch.Tensor) -> torch.Tensor:
        """boxes: (B, 4*reg_max, A) DFL logits -> (B, 1, A) quality logits. Distribution is detached."""
        B, _, A = boxes.shape
        p = boxes.detach().float().view(B, 4, self.reg_max, A).softmax(2)
        top = p.topk(self.k, dim=2).values                    # (B,4,k,A)
        stat = torch.cat([top, top.mean(2, keepdim=True)], 2)  # (B,4,k+1,A)
        # match the MLP's dtype (half-precision validation/export runs the model in fp16)
        return self.net(stat.view(B, 4 * (self.k + 1), A).to(self.net[0].weight.dtype))
