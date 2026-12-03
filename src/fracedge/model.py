"""Assemble FracEdge-YOLO (Fracture Edge-precise YOLO) by surgery on an Ultralytics YOLO11n DetectionModel.

Switches (cfg["fracedge"]): wavelet (M1), inject (M2), border (M3), alpha_iou (M4); alpha, k, m, step, topk.
Layer indices follow ultralytics/cfg/models/11/yolo11.yaml (checked for Ultralytics 8.4.220).
"""
from __future__ import annotations

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.ops import xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import bbox2dist

from .modules import BorderRefine, DetailInjection, WaveletDown, alpha_ciou

WAVELET_LAYERS = (3, 5, 17, 20)  # stride-2 Convs: backbone P2->P3, P3->P4; neck bottom-up P3->P4, P4->P5
P2_LAYER, P3_NECK_LAYER = 2, 16


def apply_fracedge(model: DetectionModel, cfg: dict) -> "FracEdgeModel":
    if cfg.get("wavelet"):
        for li in WAVELET_LAYERS:
            old = model.model[li]
            assert isinstance(old, Conv) and old.conv.stride == (2, 2), f"layer {li}: expected stride-2 Conv"
            new = WaveletDown(old)
            for a in ("f", "i", "type", "np"):
                if hasattr(old, a):
                    setattr(new, a, getattr(old, a))
            model.model[li] = new
    c_p2 = model.model[P2_LAYER].cv2.conv.out_channels
    c_p3 = model.model[P3_NECK_LAYER].cv2.conv.out_channels
    if cfg.get("inject"):
        model.inject = DetailInjection(c_p2, c_p3)
    if cfg.get("border"):
        model.brh = BorderRefine(c_p2, c_p3, k=int(cfg.get("k", 5)), m=int(cfg.get("m", 9)),
                                 step=float(cfg.get("step", 2.0)))
    if cfg.get("inject") or cfg.get("border"):
        model.save = sorted(set(model.save) | {P2_LAYER})
    model.__class__ = FracEdgeModel
    model.fracedge_cfg = dict(cfg)
    model.criterion = None
    return model


class FracEdgeModel(DetectionModel):
    fracedge_cfg: dict = {}

    def _predict_once(self, x, profile=False, embed=None):
        if embed:
            return super()._predict_once(x, profile, embed)
        img_hw = x.shape[2:]
        inject, brh = getattr(self, "inject", None), getattr(self, "brh", None)
        y, p2 = [], None
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if m.i == P2_LAYER:
                p2 = x
            if m.i == P3_NECK_LAYER:
                if inject is not None:
                    x = inject(p2, x)
                p3 = x
            y.append(x if m.i in self.save else None)
        if brh is None:
            return x
        feat = brh.edge_features(p2, p3)
        if isinstance(x, dict):  # training: the loss refines the assigned boxes
            x["edge_feat"], x["img_hw"] = feat, img_hw
            return x
        if isinstance(x, tuple):  # inference: (decoded predictions, raw dict)
            pred, raw = x
            raw["edge_feat"], raw["img_hw"] = feat, img_hw
            return self._refine_topk(pred, feat, img_hw), raw
        return self._refine_topk(x, feat, img_hw)  # export mode

    def _refine_topk(self, pred, feat, img_hw):
        """Refine the top-k (by class score) predictions of each image; pred (B, 4+nc, A), boxes xywh pixels."""
        k = min(int(self.fracedge_cfg.get("topk", 300)), pred.shape[2])
        score = pred[:, 4:].amax(1)
        idx = score.topk(k, dim=1).indices                                   # (B,k)
        boxes = pred[:, :4].gather(2, idx[:, None].expand(-1, 4, -1)).transpose(1, 2)  # (B,k,4) xywh
        bidx = torch.arange(pred.shape[0], device=pred.device)[:, None].expand(-1, k).reshape(-1)
        _, ref = self.brh(feat, xywh2xyxy(boxes.reshape(-1, 4).float()), bidx, img_hw)
        ref = xyxy2xywh(ref).view(pred.shape[0], k, 4).transpose(1, 2).to(pred.dtype)
        out = pred.clone()
        out[:, :4].scatter_(2, idx[:, None].expand(-1, 4, -1), ref)
        return out

    def init_criterion(self):
        return FracEdgeLoss(self)

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        self.criterion.brh = getattr(self, "brh", None)  # module reference only during the call (not pickled)
        self.criterion.progress = getattr(self, "train_progress", 1.0)
        try:
            return self.criterion(preds, batch)
        finally:
            self.criterion.brh = None


def _set_progress(trainer):
    """Training progress (0 at the first epoch, 1 at the last) for the alpha schedule of M4."""
    from ultralytics.utils.torch_utils import unwrap_model
    unwrap_model(trainer.model).train_progress = trainer.epoch / max(trainer.epochs - 1, 1)


class AlphaBboxLoss(BboxLoss):
    """Ultralytics BboxLoss with the CIoU term replaced by Alpha-CIoU (M4; alpha = 1 is the ordinary CIoU).
    Also records the assigner's target scores so that M3's losses can be weighted exactly like YOLO's own."""

    def __init__(self, reg_max: int = 16, alpha: float = 3.0):
        super().__init__(reg_max)
        self.alpha = alpha
        self.last_scores = self.last_scores_sum = None

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
                fg_mask, imgsz, stride):
        self.last_scores, self.last_scores_sum = target_scores, target_scores_sum
        fg = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg].sum(-1, keepdim=True)
        iou = alpha_ciou(pred_bboxes[fg], target_bboxes[fg], self.alpha)[..., None]
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
        target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
        loss_dfl = self.dfl_loss(pred_dist[fg].view(-1, self.dfl_loss.reg_max), target_ltrb[fg]) * weight
        return loss_iou, loss_dfl.sum() / target_scores_sum


class FracEdgeLoss(v8DetectionLoss):
    """Detection loss + M3 refined-box and edge losses; M4 switches IoU terms to Alpha-CIoU.

    cfg["loss_norm"]:      "mean" (version 1, batch E2): M3 terms averaged over positive boxes, unweighted.
                           "yolo" (version 2): M3 terms weighted by the assigner's target scores and divided by their
                           sum, exactly like YOLO's own box and DFL terms (same scale and focus), and the box and
                           DFL gains are shared half/half between coarse and refined terms, so the total weight of
                           localisation equals YOLO's.
    cfg["alpha_schedule"]: "fixed" (version 1): alpha from the first epoch.
                           "linear" (version 2): alpha rises from 1 (ordinary CIoU) to `alpha` over training, so early
                           training (low overlaps) is not slowed down.
    """

    def __init__(self, model, tal_topk: int = 10):
        super().__init__(model, tal_topk)
        cfg = model.fracedge_cfg
        self.alpha_max = float(cfg.get("alpha", 3.0)) if cfg.get("alpha_iou") else 1.0
        self.schedule = cfg.get("alpha_schedule", "fixed")
        self.norm = cfg.get("loss_norm", "mean")
        self.bbox_loss = AlphaBboxLoss(self.reg_max, self.alpha_max).to(self.device)
        self.progress = 1.0  # training progress in [0, 1], set by the model before each call
        self.brh = None
        self.last_edge = {}

    def current_alpha(self) -> float:
        if self.alpha_max == 1.0 or self.schedule == "fixed":
            return self.alpha_max
        return 1.0 + (self.alpha_max - 1.0) * min(max(self.progress, 0.0), 1.0)

    def loss(self, preds, batch):
        bs = preds["boxes"].shape[0]
        alpha = self.current_alpha()
        self.bbox_loss.alpha = alpha
        (fg_mask, _, target_bboxes, anchor_points, stride_tensor), loss, items =             self.get_assigned_targets_and_loss(preds, batch)
        if self.brh is None or "edge_feat" not in preds:
            return loss * bs, items
        b, a = fg_mask.nonzero(as_tuple=True)
        if len(b):
            pred_distri = preds["boxes"].permute(0, 2, 1)
            with torch.no_grad():
                coarse = (self.bbox_decode(anchor_points, pred_distri.float()) * stride_tensor)[b, a]
            tgt = target_bboxes[b, a].float()
            logits, refined = self.brh(preds["edge_feat"], coarse, b, preds["img_hw"])
            r_iou = 1.0 - alpha_ciou(refined.float(), tgt, alpha)                          # (N,)
            r_edge = self.brh.edge_loss(logits, self.brh.edge_targets(coarse, tgt)).mean(-1)  # (N,)
            if self.norm == "yolo":
                w = self.bbox_loss.last_scores[b, a].sum(-1).float()
                tss = self.bbox_loss.last_scores_sum.float()
                l_iou, l_edge = (r_iou * w).sum() / tss, (r_edge * w).sum() / tss
            else:
                l_iou, l_edge = r_iou.mean(), r_edge.mean()
            add = torch.stack([l_iou * self.hyp.box, l_iou.new_zeros(()), l_edge * self.hyp.dfl])
            if self.norm == "yolo":  # keep YOLO's total localisation weight: half coarse, half refined
                keep = loss.new_tensor([0.5, 1.0, 0.5])
                loss = loss * keep + add * (1.0 - keep)
            else:
                loss = loss + add
            self.last_edge = {"refined_iou_loss": float(l_iou.detach()), "edge_loss": float(l_edge.detach()),
                              "mean_abs_move_px": float((refined - coarse).abs().mean().detach()), "alpha": alpha}
        return loss * bs, dict(zip(self.loss_names, loss.detach()))


class FracEdgeTrainer(DetectionTrainer):
    """Set FracEdgeTrainer.fracedge = {...} before training."""

    fracedge: dict = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_epoch_start", _set_progress)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        if weights:
            model.load(weights)
        return apply_fracedge(model, self.fracedge)
