"""MFDetectionLoss: standard YOLO loss on the (composed) scores + masked auxiliary factor losses.

The auxiliary term is added to the classification component, so Ultralytics still logs 3 losses
(box, cls, dfl). Baselines L1/L2 (class-weighted / focal BCE) replace the classification term.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8DetectionLoss

from . import HEALTHY_ID
from .compose import factor_logprobs
from .taxonomy import TRAIN_COUNTS


class MFDetectionLoss(v8DetectionLoss):
    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        self.head = model.model[-1]
        counts = torch.tensor([TRAIN_COUNTS[c] for c in range(self.nc)], dtype=torch.float32)
        w = (counts.sum() / (self.nc * counts)) ** 0.5  # L1: sqrt inverse-frequency class weights
        self.cls_weight = (w / w.mean()).to(self.device)
        self.last_aux = 0.0

    # --- helpers -----------------------------------------------------------------------
    def _assigned_classes(self, batch, target_gt_idx, fg_mask, batch_size):
        """Class id of the GT assigned to each anchor; -1 for background. Shape (B, A)."""
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=torch.ones(4, device=self.device))
        gt_labels = targets[..., 0].long()  # (B, M)
        if gt_labels.shape[1] == 0:
            return torch.full_like(fg_mask, -1, dtype=torch.long)
        cls = gt_labels.gather(1, target_gt_idx.long())
        return torch.where(fg_mask.bool(), cls, torch.full_like(cls, -1))

    def _aux_loss(self, raw, cls_anchor):
        """Masked group / pattern / displacement losses averaged over fracture foreground anchors."""
        h, tax = self.head, self.head.tax
        valid = (cls_anchor >= 0) & (cls_anchor != HEALTHY_ID)
        if not valid.any():
            return raw.sum() * 0.0
        c = cls_anchor[valid]  # (N,)
        rawv = raw.permute(0, 2, 1)[valid].float().unsqueeze(-1)  # (N, F, 1)
        if h.mode == "flat_aux":
            zg = rawv[:, h.nc:, 0]
            return F.cross_entropy(zg, tax.cls_group.to(c.device)[c])
        tau = h.tau
        lp = factor_logprobs(rawv, tax, tau=tau)
        g = tax.cls_group.to(c.device)[c]
        p = tax.cls_pattern.to(c.device)[c]
        idx = torch.arange(len(c), device=c.device)
        if tax.use_root:
            l_group = -lp["group"][idx, g, 0].mean()
        else:  # independent group sigmoids: one-hot BCE
            zg = rawv[:, tax.sl_group, 0] + (tau * tax.log_prior_group.to(c.device) if tau else 0)
            l_group = F.binary_cross_entropy_with_logits(zg, F.one_hot(g, tax.nG).float())
        l_pattern = -lp["pattern"][idx, p, 0].mean()
        loss = l_group + l_pattern
        if tax.has_disp:
            d = tax.cls_disp.to(c.device)[c]
            m = d >= 0
            if m.any():
                zd = rawv[:, tax.sl_disp, 0][m, 0]
                loss = loss + F.binary_cross_entropy_with_logits(zd, d[m].float())
        return loss

    # --- main --------------------------------------------------------------------------
    def loss(self, preds, batch):
        h = self.head
        batch_size = preds["boxes"].shape[0]
        if h.loss_kind in ("cw", "focal"):
            return self._loss_reweighted(preds, batch)
        (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor), loss, _ =             self.get_assigned_targets_and_loss(preds, batch)
        if h.mode == "mf_dec" and preds.get("mf_scores") is not None:
            cls_anchor = self._assigned_classes(batch, target_gt_idx, fg_mask, batch_size)
            with torch.no_grad():  # soft targets as in task-aligned learning: one-hot class x IoU(pred, GT)
                pb = self.bbox_decode(anchor_points, preds["boxes"].permute(0, 2, 1).float()) * stride_tensor
                iou = torch.zeros(fg_mask.shape, device=pb.device)
                if bool(fg_mask.any()):
                    from ultralytics.utils.metrics import bbox_iou
                    iou[fg_mask.bool()] = bbox_iou(pb[fg_mask.bool()], target_bboxes[fg_mask.bool()], xywh=False).view(-1).clamp(0, 1)
                tgt = torch.zeros(*fg_mask.shape, self.nc, device=pb.device)
                fgc = cls_anchor.clamp_min(0)
                tgt.scatter_(2, fgc.unsqueeze(-1), iou.unsqueeze(-1))
                tgt = tgt * fg_mask.unsqueeze(-1).float()
            mf = preds["mf_scores"].permute(0, 2, 1).float()
            l_mf = F.binary_cross_entropy_with_logits(mf, tgt, reduction="sum") / tgt.sum().clamp_min(1.0)
            l_fac = self._aux_loss(preds["factors"], cls_anchor) if h.lambda_a > 0 else l_mf * 0.0
            self.last_aux = float((l_mf + l_fac).detach())
            loss = loss.clone()
            loss[1] = loss[1] + self.hyp.cls * l_mf + h.lambda_a * l_fac
            return loss * batch_size, dict(zip(self.loss_names, loss.detach()))
        if h.mode in ("mf", "flat_aux") and h.lambda_a > 0:
            cls_anchor = self._assigned_classes(batch, target_gt_idx, fg_mask, batch_size)
            aux = self._aux_loss(preds["factors"], cls_anchor)
            self.last_aux = float(aux.detach())
            loss = loss.clone()
            loss[1] = loss[1] + h.lambda_a * aux
        return loss * batch_size, dict(zip(self.loss_names, loss.detach()))

    def _loss_reweighted(self, preds, batch):
        """Class-weighted (L1) or focal (L2) BCE: wrap self.bce for one call."""
        h = self.head
        orig = self.bce
        w = self.cls_weight.view(1, 1, -1)
        gamma = h.focal_gamma

        def bce_cw(pred, target):
            return orig(pred, target) * w.to(pred.dtype)

        def bce_focal(pred, target):
            base = orig(pred, target)
            p = pred.sigmoid()
            pt = target * p + (1 - target) * (1 - p)
            return base * (1.0 - pt).pow(gamma)

        self.bce = bce_cw if h.loss_kind == "cw" else bce_focal
        try:
            batch_size = preds["boxes"].shape[0]
            loss = self.get_assigned_targets_and_loss(preds, batch)[1]
        finally:
            self.bce = orig
        return loss * batch_size, dict(zip(self.loss_names, loss.detach()))
