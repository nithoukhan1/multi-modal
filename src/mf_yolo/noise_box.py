"""FracPrior-YOLO M3 (noise-aware box learning).

YOLO11 predicts each box edge (left, top, right, bottom) as a distribution over reg_max = 16 bins (distance from the
anchor in units of the stride) and trains it with Distribution Focal Loss (DFL), whose target puts all mass on the two
bins next to the labelled edge, i.e. it treats every labelled edge as exact.

HBFMID's box edges are not exact: our diagnostics found 5-7 px random edge disagreement and loose boxes (notes/19, S13).
M3 replaces the two-bin DFL target by a discretised Gaussian centred on the labelled edge whose width is an
annotation-noise prior proportional to the box side:

    sigma_edge (bins) = max(rel * side / stride, min_sigma),   side = box width for left/right, height for top/bottom

and trains the edge distribution with the cross-entropy to that target. The prediction (expected value of the
distribution) and the CIoU term are unchanged, so inference is identical to YOLO11n. rel = 0.05 and min_sigma = 0.5 bin
are fixed a priori (about 5 % edge variability between annotators; half a bin keeps sub-bin information), not tuned on
validation.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import bbox2dist


def gaussian_edge_targets(target_ltrb: torch.Tensor, sigma: torch.Tensor, reg_max: int) -> torch.Tensor:
    """(N, 4) continuous edge distances in bins and (N, 4) sigmas -> (N, 4, reg_max) target distributions."""
    bins = torch.arange(reg_max, device=target_ltrb.device, dtype=target_ltrb.dtype)
    t = target_ltrb.clamp(0, reg_max - 1 - 0.01).unsqueeze(-1)
    logits = -0.5 * ((bins - t) / sigma.unsqueeze(-1)) ** 2
    return torch.softmax(logits, -1)


class NoiseAwareBboxLoss(BboxLoss):
    def __init__(self, reg_max: int = 16, rel: float = 0.05, min_sigma: float = 0.5):
        super().__init__(reg_max)
        self.reg_max, self.rel, self.min_sigma = reg_max, float(rel), float(min_sigma)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
                fg_mask, imgsz, stride):
        loss_iou, _ = super().forward(pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                      target_scores_sum, fg_mask, imgsz, stride)
        fg = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg].sum(-1, keepdim=True)
        tb = target_bboxes[fg]  # xyxy in units of each anchor's stride (= bins)
        target_ltrb = bbox2dist(anchor_points[fg[1]], tb)  # anchor_points: (A, 2), shared by the batch
        wh = (tb[:, 2:] - tb[:, :2]).clamp(min=0)
        side = torch.cat([wh[:, :1], wh[:, 1:], wh[:, :1], wh[:, 1:]], -1)  # l, t, r, b
        sigma = (self.rel * side).clamp(min=self.min_sigma)
        target = gaussian_edge_targets(target_ltrb.float(), sigma.float(), self.reg_max)
        logp = F.log_softmax(pred_dist[fg].view(-1, 4, self.reg_max).float(), -1)
        ce = -(target * logp).sum(-1).mean(-1, keepdim=True)  # mean over the 4 edges, like DFL
        loss_dfl = (ce * weight).sum() / target_scores_sum
        return loss_iou, loss_dfl


class NoiseAwareLoss(v8DetectionLoss):
    def __init__(self, model, tal_topk: int = 10):
        super().__init__(model, tal_topk)
        cfg = getattr(model, "noise_box_cfg", {}) or {}
        self.bbox_loss = NoiseAwareBboxLoss(self.reg_max, cfg.get("rel", 0.05), cfg.get("min_sigma", 0.5)).to(self.device)


class NoiseAwareModel(DetectionModel):
    noise_box_cfg: dict = {}

    def init_criterion(self):
        return NoiseAwareLoss(self)


def apply_noise_box(model: DetectionModel, cfg: dict) -> NoiseAwareModel:
    model.__class__ = NoiseAwareModel
    model.noise_box_cfg = dict(cfg)
    model.criterion = None
    return model


def make_noise_box_trainer(base, noise_cfg: dict):
    class NoiseBoxTrainer(base):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            return apply_noise_box(model, noise_cfg)

    return NoiseBoxTrainer
