"""FracEdge-YOLO (Fracture Edge-precise YOLO) modules — see notes/16_FRACEDGE_YOLO_COMPLETE_PLAN.md.

M1  WaveletDown        Wavelet Detail-Preserving Downsampling: stride-2 Conv + zero-initialised Haar-wavelet branch.
M2  DetailInjection    High-Resolution Detail Injection: stride-4 (P2) features -> Haar -> added to the P3 neck output.
M3  BorderRefine       Border Refinement Head: per-edge correction (+-8 px) from features sampled across each box edge.
M4  alpha_ciou         High-Precision Box Objective: Alpha-CIoU (power IoU), alpha = 3.
All learnable branches start at zero, so the assembled model starts as the exact YOLO11n.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_dwt(x: torch.Tensor) -> torch.Tensor:
    """Single-level 2-D Haar transform: (B,C,H,W) -> (B,4C,ceil(H/2),ceil(W/2)) = [LL, LH, HL, HH] (lossless)."""
    if x.shape[2] % 2 or x.shape[3] % 2:
        x = F.pad(x, (0, x.shape[3] % 2, 0, x.shape[2] % 2), mode="replicate")
    a, b = x[..., 0::2, 0::2], x[..., 1::2, 0::2]
    c, d = x[..., 0::2, 1::2], x[..., 1::2, 1::2]
    return torch.cat([(a + b + c + d), (-a - b + c + d), (-a + b - c + d), (a - b - c + d)], 1) * 0.5


class WaveletDown(nn.Module):
    """M1: out = Conv_s2(x) + BN0(Conv1x1(HaarDWT(x))); BN0 scale starts at 0 (branch silent at start)."""

    def __init__(self, conv: nn.Module):
        super().__init__()
        self.conv = conv  # the original Ultralytics Conv (stride 2), kept unchanged
        c1, c2 = conv.conv.in_channels, conv.conv.out_channels
        self.proj = nn.Conv2d(4 * c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        nn.init.zeros_(self.bn.weight)

    def forward(self, x):
        return self.conv(x) + self.bn(self.proj(haar_dwt(x)))


class DetailInjection(nn.Module):
    """M2: P2 (stride 4) -> Haar -> Conv1x1 -> BN0, added to the P3 neck output (stride 8)."""

    def __init__(self, c_p2: int, c_out: int):
        super().__init__()
        self.proj = nn.Conv2d(4 * c_p2, c_out, 1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        nn.init.zeros_(self.bn.weight)

    def forward(self, p2, p3):
        d = self.bn(self.proj(haar_dwt(p2)))
        if d.shape[2:] != p3.shape[2:]:
            d = F.interpolate(d, size=p3.shape[2:], mode="bilinear", align_corners=False)
        return p3 + d


class BorderRefine(nn.Module):
    """M3: Border Refinement Head.

    Edge feature map F (stride 4) = SiLU(BN(Conv1x1([P2, up2(P3_neck)]))).
    For each box edge, K points along the edge x M positions across it (outward displacement s in [-R, R], step `step`)
    are sampled from F; max over the K along-edge points gives a (C, M) profile running inside -> outside.
    A shared 1-D network maps the profile to M logits; the edge moves outward by sum(softmax * s).
    The last layer is zero-initialised: uniform probabilities, symmetric s -> zero correction at start.
    """

    def __init__(self, c_p2: int, c_p3: int, c: int = 32, k: int = 5, m: int = 9, step: float = 2.0):
        super().__init__()
        assert m % 2 == 1
        self.k, self.m = k, m
        self.fuse = nn.Sequential(nn.Conv2d(c_p2 + c_p3, c, 1, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.head = nn.Sequential(nn.Conv1d(c, c, 3, padding=1), nn.SiLU(), nn.Conv1d(c, 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("s", (torch.arange(m, dtype=torch.float32) - m // 2) * step, persistent=False)
        self.register_buffer("t", (torch.arange(k, dtype=torch.float32) + 0.5) / k, persistent=False)

    @property
    def radius(self) -> float:
        return float(self.s[-1])

    def edge_features(self, p2, p3):
        up = F.interpolate(p3, size=p2.shape[2:], mode="nearest")
        return self.fuse(torch.cat([p2, up], 1))

    def sample_points(self, boxes):
        """boxes (N,4) xyxy pixels -> (N,4,K,M,2) sample points (x,y) in pixels; edges ordered x1,y1,x2,y2."""
        x1, y1, x2, y2 = boxes.unbind(-1)
        s, t = self.s.to(boxes.dtype), self.t.to(boxes.dtype)
        N, K, M = boxes.shape[0], self.k, self.m
        along_y = (y1[:, None] + t[None] * (y2 - y1)[:, None])[:, :, None].expand(N, K, M)
        along_x = (x1[:, None] + t[None] * (x2 - x1)[:, None])[:, :, None].expand(N, K, M)
        left = torch.stack([(x1[:, None] - s[None])[:, None, :].expand(N, K, M), along_y], -1)
        top = torch.stack([along_x, (y1[:, None] - s[None])[:, None, :].expand(N, K, M)], -1)
        right = torch.stack([(x2[:, None] + s[None])[:, None, :].expand(N, K, M), along_y], -1)
        bottom = torch.stack([along_x, (y2[:, None] + s[None])[:, None, :].expand(N, K, M)], -1)
        return torch.stack([left, top, right, bottom], 1)

    def forward(self, feat, boxes, bidx, img_hw):
        """feat (B,C,h,w) edge features; boxes (N,4) xyxy pixels (no gradient needed); bidx (N,) image index;
        img_hw (H, W) of the network input. Returns logits (N,4,M) and refined boxes (N,4)."""
        N = boxes.shape[0]
        if N == 0:
            return boxes.new_zeros(0, 4, self.m), boxes
        H, W = img_hw
        pts = self.sample_points(boxes.float())                                     # (N,4,K,M,2)
        grid = torch.stack([pts[..., 0] / W * 2 - 1, pts[..., 1] / H * 2 - 1], -1)
        C = feat.shape[1]
        prof = feat.new_zeros(N, 4, C, self.m)
        for b in bidx.unique():
            sel = bidx == b
            g = grid[sel].view(1, -1, self.k * self.m, 2).to(feat.dtype)            # (1, n*4, K*M, 2)
            smp = F.grid_sample(feat[b:b + 1], g, mode="bilinear", padding_mode="border", align_corners=False)
            smp = smp.view(C, -1, 4, self.k, self.m).amax(3)                         # (C, n, 4, M)
            prof[sel] = smp.permute(1, 2, 0, 3)
        logits = self.head(prof.view(N * 4, C, self.m)).view(N, 4, self.m)
        delta = (logits.float().softmax(-1) * self.s).sum(-1)                        # outward move per edge
        sign = boxes.new_tensor([-1.0, -1.0, 1.0, 1.0])
        return logits, boxes + sign * delta.to(boxes.dtype)

    def edge_targets(self, coarse, target):
        """Outward displacement that moves each coarse edge onto the target edge, clipped to the profile range."""
        sign = coarse.new_tensor([-1.0, -1.0, 1.0, 1.0])
        return ((target - coarse) * sign).clamp(-self.radius + 1e-3, self.radius - 1e-3)

    def edge_loss(self, logits, d):
        """Distribution-focal-style cross-entropy: target displacement d split between its two nearest bins."""
        step = float(self.s[1] - self.s[0])
        pos = (d + self.radius) / step                                               # in [0, M-1)
        lo = pos.floor().long().clamp(0, self.m - 2)
        wr = pos - lo.float()
        logp = logits.float().log_softmax(-1)
        return -(logp.gather(-1, lo[..., None])[..., 0] * (1 - wr) + logp.gather(-1, (lo + 1)[..., None])[..., 0] * wr)


def alpha_ciou(b1: torch.Tensor, b2: torch.Tensor, alpha: float = 3.0, eps: float = 1e-7) -> torch.Tensor:
    """Alpha-CIoU (He et al., NeurIPS 2021): IoU^a - (rho^2/c^2)^a - (beta*v)^a, boxes xyxy (..., 4).
    alpha = 1 gives the ordinary CIoU used by Ultralytics."""
    b1x1, b1y1, b1x2, b1y2 = b1.unbind(-1)
    b2x1, b2y1, b2x2, b2y2 = b2.unbind(-1)
    w1, h1 = (b1x2 - b1x1).clamp(min=eps), (b1y2 - b1y1).clamp(min=eps)
    w2, h2 = (b2x2 - b2x1).clamp(min=eps), (b2y2 - b2y1).clamp(min=eps)
    inter = (torch.min(b1x2, b2x2) - torch.max(b1x1, b2x1)).clamp(0) * (torch.min(b1y2, b2y2) - torch.max(b1y1, b2y1)).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    cw = torch.max(b1x2, b2x2) - torch.min(b1x1, b2x1)
    ch = torch.max(b1y2, b2y2) - torch.min(b1y1, b2y1)
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((b2x1 + b2x2 - b1x1 - b1x2) ** 2 + (b2y1 + b2y2 - b1y1 - b1y2) ** 2) / 4
    v = (4 / math.pi ** 2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    with torch.no_grad():
        beta = v / (v - iou + (1 + eps))
    if alpha == 1:
        return iou - (rho2 / c2 + v * beta)
    return iou.clamp(min=eps).pow(alpha) - (rho2 / c2).pow(alpha) - (beta * v).clamp(min=0).pow(alpha)
