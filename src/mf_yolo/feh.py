"""FEH-YOLO: training-only Fracture-Evidence Heatmap supervision.

From each fracture box (Healthy excluded) an elliptical Gaussian "evidence" map is built at the resolution of
selected neck levels (default P3 and P4). A tiny head (3x3 conv - SiLU - 1x1 conv) on those neck features learns to
predict the map with a penalty-reduced focal loss (CenterNet / CornerNet style). The head is used only in training;
inference and validation use the unchanged YOLO path, so the deployed model is a plain detector.

Loss: L = L_det + lambda_h * mean_levels( FocalHeat(pred_l, target_l) )
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK

from . import HEALTHY_ID


def evidence_heatmap(batch: dict, bs: int, h: int, w: int, sigma_scale: float = 0.25, device=None) -> torch.Tensor:
    """(B,1,h,w) target: max over fracture boxes of exp(-dx^2/2sx^2 - dy^2/2sy^2), sx = sigma_scale * box width."""
    device = device or batch["img"].device
    out = torch.zeros(bs, 1, h, w, device=device)
    bidx = batch["batch_idx"].view(-1).long().to(device)
    cls = batch["cls"].view(-1).to(device)
    bx = batch["bboxes"].to(device)  # normalized xywh
    keep = cls != HEALTHY_ID
    if not bool(keep.any()):
        return out
    bidx, bx = bidx[keep], bx[keep]
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    cx, cy = bx[:, 0].view(-1, 1, 1), bx[:, 1].view(-1, 1, 1)
    sx = (bx[:, 2] * sigma_scale).clamp_min(0.5 / w).view(-1, 1, 1)
    sy = (bx[:, 3] * sigma_scale).clamp_min(0.5 / h).view(-1, 1, 1)
    g = torch.exp(-((xs.view(1, 1, w) - cx) ** 2) / (2 * sx ** 2) - ((ys.view(1, h, 1) - cy) ** 2) / (2 * sy ** 2))
    # exact peak of 1 at the cell that contains each box centre (needed by the focal loss)
    ci = (bx[:, 0] * w).long().clamp(0, w - 1)
    cj = (bx[:, 1] * h).long().clamp(0, h - 1)
    g[torch.arange(len(bx), device=device), cj, ci] = 1.0
    for b in bidx.unique():
        out[b, 0] = g[bidx == b].amax(0)
    return out


def focal_heat_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """Penalty-reduced pixel-wise focal loss (CornerNet/CenterNet), normalised by the number of peaks."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1.0).float()
    neg = 1.0 - pos
    pos_loss = torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = torch.log(1 - p) * p ** alpha * (1 - target) ** beta * neg
    n = pos.sum().clamp_min(1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / n


class FEHHead(nn.Module):
    def __init__(self, chs):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, max(16, c // 2), 3, padding=1), nn.SiLU(), nn.Conv2d(max(16, c // 2), 1, 1))
            for c in chs)
        for h in self.heads:  # start predicting "no evidence" (stable focal loss at init)
            nn.init.constant_(h[-1].bias, -4.6)

    def forward(self, feats):
        return [h(f.float()) for h, f in zip(self.heads, feats)]


class FEHDetectionModel(DetectionModel):
    feh_cfg: dict = {}

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        train_aux = preds is None and self.training
        if preds is None:
            preds = self.forward(batch["img"])
        loss, items = self.criterion(preds, batch)
        if not train_aux:
            return loss, items
        p = self.criterion.parse_output(preds)
        levels = self.feh_cfg.get("levels", [0, 1])
        feats = [p["feats"][i] for i in levels]
        outs = self.feh_head(feats)
        bs = batch["img"].shape[0]
        lh = 0.0
        for o in outs:
            t = evidence_heatmap(batch, bs, o.shape[2], o.shape[3], self.feh_cfg.get("sigma_scale", 0.25), o.device)
            lh = lh + focal_heat_loss(o, t)
        lh = lh / len(outs)
        self.last_feh = float(lh.detach())
        return loss.sum() + self.feh_cfg.get("lambda", 0.5) * lh * bs, items


class FEHTrainer(DetectionTrainer):
    """Set FEHTrainer.feh = {...} before training."""

    feh: dict = {}

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        if weights:
            model.load(weights)
        det = model.model[-1]
        chs = [seq[0].conv.in_channels for seq in det.cv2]
        levels = self.feh.get("levels", [0, 1])
        model.__class__ = FEHDetectionModel
        model.feh_head = FEHHead([chs[i] for i in levels])
        model.feh_cfg = dict(self.feh)
        model.criterion = None
        return model
