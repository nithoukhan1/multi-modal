"""ECR-Frac training: clean + corrupted view of every batch, region/context corruption, weighted consistency.

ECR-M  (ECR-Frac full method)              : each image's corrupted view degrades the fracture region, the context,
                                              or the whole image; localisation consistency is weighted per foreground
                                              anchor by teacher reliability x evidence degradation (see `weights`).
ECR-B03 (uniform consistency control)      : whole-image corruption only, equal weights.
ECR-D  (ECR-Frac + degradation predictor)  : ECR-M plus a training-only degradation head (degradation_head.DegHead)
                                              on both views: it predicts the corruption family and normalised strength
                                              of the corrupted view and "none" for the clean view, from the neck
                                              features (config ecr.deg_alpha > 0). The corruption labels are the ones
                                              ECR-Frac itself drew, so no extra augmentation is added.

Teacher = the same model on the clean view, gradient stopped (documented deviation from the original concept,
which used a separately trained frozen teacher). Everything here is training-only: the deployed model is a plain
YOLO11n; inference and validation use the standard path.

Loss per batch:
    L = L_det(clean) + L_det(corrupted) + lambda_loc * L_loc + lambda_sub * L_sub  (+ deg_alpha * L_deg for ECR-D)
    L_deg = CE(type, clean -> none) + CE(type, corrupted -> family) + MSE(strength, corrupted)  (ECR-D only)
    L_loc = sum_i w_i * mean_side KL( DFL_clean_i || DFL_corr_i ) / sum_i w_i        (foreground anchors i)
    L_sub = sum_i BCE( cls_corr_i , sigmoid(cls_clean_i) ) / n_fg                      (subtype term, equal weights)
    w_i   = IoU(clean box_i, GT_i) * (1 + gamma * e_i)  for 'evidence' weighting   (e_i = 1 if the fracture region
            of the image was degraded (region or whole-image mode), 0 if only the context was degraded)
    w_i   = 1                                            for 'uniform' weighting
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou

from mf_yolo import HEALTHY_ID
from .corruptions import SEEN

MARGIN = 0.10
FEATHER_K = 9  # odd kernel (px) for mask feathering by average pooling


# ----------------------------------------------------------------------------- GPU corruptions
def _gauss_kernel(sigma: float, device, dtype):
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def corrupt_gpu(img: torch.Tensor, family: str, level: float, scale: float = 1.0) -> torch.Tensor:
    """img (3,H,W) float in [0,1] -> corrupted copy (same families as corruptions.SEEN).

    The levels are defined in pixels of a 640-pixel image. scale = training image size / 640 keeps the same physical
    degradation at other sizes (wider blur, coarser low resolution, noise drawn at 640 and enlarged with the image).
    scale = 1 is the original behaviour."""
    if family == "blur":
        k = _gauss_kernel(level * scale, img.device, img.dtype)
        x = img.unsqueeze(0)
        pad = len(k) // 2
        x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
        x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
        return x[0]
    if family == "noise":
        if scale != 1.0:
            h, w = img.shape[1:]
            n = torch.randn(1, 1, max(1, round(h / scale)), max(1, round(w / scale)), device=img.device, dtype=img.dtype)
            return (img + F.interpolate(n, size=(h, w), mode="bilinear", align_corners=False)[0] * level).clamp(0, 1)
        return (img + torch.randn_like(img[:1]) * level).clamp(0, 1)
    if family == "contrast":
        m = img.mean()
        return (m + (img - m) * level).clamp(0, 1)
    if family == "lowres":
        h, w = img.shape[1:]
        f = max(1, int(round(level))) * scale
        small = F.interpolate(img.unsqueeze(0), size=(max(1, int(h // f)), max(1, int(w // f))), mode="area")
        return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)[0]
    raise ValueError(family)


def sample_corruption():
    fam = random.choice(list(SEEN))
    lo, hi = SEEN[fam][0], SEEN[fam][-1]
    return fam, random.uniform(min(lo, hi), max(lo, hi))


def region_mask(boxes_xyxy: torch.Tensor, h: int, w: int, device) -> torch.Tensor:
    """Hard (1,H,W) mask of fracture boxes enlarged by MARGIN; boxes in pixels."""
    m = torch.zeros(1, h, w, device=device)
    for x1, y1, x2, y2 in boxes_xyxy.tolist():
        bw, bh = x2 - x1, y2 - y1
        xa, ya = int(max(0, x1 - MARGIN * bw)), int(max(0, y1 - MARGIN * bh))
        xb, yb = int(min(w, x2 + MARGIN * bw)), int(min(h, y2 + MARGIN * bh))
        m[:, ya:yb, xa:xb] = 1.0
    return m


def feather(m: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    k = FEATHER_K if scale == 1.0 else 2 * round(FEATHER_K * scale / 2 - 0.5) + 1  # odd
    return F.avg_pool2d(m.unsqueeze(0), k, stride=1, padding=k // 2)[0].clamp(0, 1)


def make_corrupted_view(batch: dict, modes: list[str], return_deg: bool = False, scale: float = 1.0):
    """Return corrupted images (B,3,H,W) and per-image evidence flag e (1 = fracture region degraded).

    With return_deg, also return deg (B,2) = [corruption family index, normalised strength in 0..1] of each image's
    corruption (the labels of the ECR-D degradation head). The random draws are identical either way."""
    from .degradation_head import FAMS, _norm_strength
    img = batch["img"]
    B, _, H, W = img.shape
    out = img.clone()
    e = torch.zeros(B, device=img.device)
    deg = torch.zeros(B, 2, device=img.device)
    bidx = batch["batch_idx"].view(-1)
    cls = batch["cls"].view(-1)
    bx = batch["bboxes"]  # normalized xywh
    for b in range(B):
        sel = (bidx == b) & (cls != HEALTHY_ID)
        mode = random.choice(modes)
        if mode != "whole" and not bool(sel.any()):
            mode = "whole"  # no fracture box: region/context undefined
        fam, lvl = sample_corruption()
        deg[b, 0], deg[b, 1] = float(FAMS.index(fam)), _norm_strength(fam, lvl)
        cor = corrupt_gpu(img[b], fam, lvl, scale)
        if mode == "whole":
            out[b] = cor
            e[b] = 1.0
            continue
        xywh = bx[sel]
        xyxy = torch.stack([(xywh[:, 0] - xywh[:, 2] / 2) * W, (xywh[:, 1] - xywh[:, 3] / 2) * H,
                            (xywh[:, 0] + xywh[:, 2] / 2) * W, (xywh[:, 1] + xywh[:, 3] / 2) * H], 1)
        hard = region_mask(xyxy, H, W, img.device)
        m = feather(hard, scale) if mode == "region" else feather(1.0 - hard, scale)
        out[b] = img[b] * (1 - m) + cor * m
        e[b] = 1.0 if mode == "region" else 0.0
    return (out, e, deg) if return_deg else (out, e)


# ---------------------------------------------------------------------------------- model / loss
class ECRDetectionModel(DetectionModel):
    """DetectionModel with two-view consistency training. `ecr` dict set by ECRTrainer."""

    ecr: dict = {}

    def init_criterion(self):
        return v8DetectionLoss(self)

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is not None or not self.training or not self.ecr:
            return super().loss(batch, preds)  # validation / standard path
        c = self.criterion
        cfg = self.ecr
        use_deg = getattr(self, "deg_head", None) is not None and cfg.get("deg_alpha", 0) > 0
        x_corr, e, deg = make_corrupted_view(batch, cfg.get("modes", ["whole"]), return_deg=True,
                                             scale=cfg.get("corr_scale", 1.0))
        bs = batch["img"].shape[0]
        early = getattr(self, "early_backward", None) if not use_deg else None
        if early is None:
            p_clean = self.forward(batch["img"])
            p_corr = self.forward(x_corr)
            (fg, gt_idx, tgt_boxes, anchors, strides), l_clean, _ = c.get_assigned_targets_and_loss(p_clean, batch)
        else:
            # Large images: back-propagate the clean view before running the corrupted one. The consistency teacher is
            # gradient-free, so the clean view's only gradient is L_det(clean); the summed gradient is the same, but
            # only one view's activations are in GPU memory at a time.
            p_clean = self.forward(batch["img"])
            (fg, gt_idx, tgt_boxes, anchors, strides), l_clean, _ = c.get_assigned_targets_and_loss(p_clean, batch)
            early(l_clean.sum() * bs)
            torch.clear_autocast_cache()
            p_clean = {k: p_clean[k].detach() for k in ("boxes", "scores")}
            l_clean = l_clean.detach()
            p_corr = self.forward(x_corr)
        _, l_corr, _ = c.get_assigned_targets_and_loss(p_corr, batch)
        l_det = l_clean + l_corr
        l_loc, l_sub = self._consistency(c, p_clean, p_corr, fg, tgt_boxes, anchors, strides, e)
        total = l_det.sum() + cfg.get("lambda_loc", 1.0) * l_loc + cfg.get("lambda_sub", 0.25) * l_sub
        if use_deg:
            l_deg = self._degradation_loss(c, p_clean, p_corr, deg)
            total = total + cfg["deg_alpha"] * l_deg
            self.last_deg = float(l_deg.detach())
        items = l_det.detach().clone()
        items[1] = items[1] + (cfg.get("lambda_sub", 0.25) * l_sub).detach()
        items[2] = items[2] + (cfg.get("lambda_loc", 1.0) * l_loc).detach()
        self.last_ecr = {"loc": float(l_loc.detach()), "sub": float(l_sub.detach())}
        return total * bs, dict(zip(c.loss_names, items))

    def _degradation_loss(self, c, p_clean, p_corr, deg):
        """ECR-D: clean view -> 'none'; corrupted view -> its corruption family and normalised strength."""
        from .degradation_head import NONE_ID
        lg_c, _ = self.deg_head(c.parse_output(p_clean)["feats"])
        lg_k, st_k = self.deg_head(c.parse_output(p_corr)["feats"])
        none = torch.full((lg_c.shape[0],), NONE_ID, dtype=torch.long, device=lg_c.device)
        l_type = F.cross_entropy(lg_c, none) + F.cross_entropy(lg_k, deg[:, 0].long())
        l_str = F.mse_loss(torch.sigmoid(st_k), deg[:, 1])
        return l_type + l_str

    def _consistency(self, c, p_clean, p_corr, fg, tgt_boxes, anchors, strides, e):
        zero = p_corr["boxes"].sum() * 0.0
        if not bool(fg.any()):
            return zero, zero
        rm = c.reg_max
        d_clean = p_clean["boxes"].permute(0, 2, 1).float()  # (B, A, 4*rm)
        d_corr = p_corr["boxes"].permute(0, 2, 1).float()
        B, A, _ = d_clean.shape
        q_t = F.softmax(d_clean.view(B, A, 4, rm).detach(), -1)
        logq_s = F.log_softmax(d_corr.view(B, A, 4, rm), -1)
        kl = (q_t * (torch.log(q_t.clamp_min(1e-8)) - logq_s)).sum(-1).mean(-1)  # (B, A)
        if self.ecr.get("weighting", "uniform") == "evidence":
            with torch.no_grad():
                pb = c.bbox_decode(anchors, d_clean.detach()) * strides  # pixels, xyxy
                iou = bbox_iou(pb[fg], tgt_boxes[fg], xywh=False).view(-1).clamp(0, 1)
                eb = e.view(B, 1).expand(B, A)[fg]
                w = iou * (1.0 + self.ecr.get("gamma", 1.0) * eb)
        else:
            w = torch.ones(int(fg.sum()), device=kl.device)
        l_loc = (w * kl[fg]).sum() / w.sum().clamp_min(1e-6)
        s_t = p_clean["scores"].permute(0, 2, 1).float().detach().sigmoid()
        s_s = p_corr["scores"].permute(0, 2, 1).float()
        l_sub = F.binary_cross_entropy_with_logits(s_s[fg], s_t[fg], reduction="mean")
        return l_loc, l_sub


class _EarlyBackward:
    """Scaled backward pass through the trainer's AMP scaler. Dropped when the model is copied or saved (EMA,
    checkpoints), because the trainer itself must not be stored with the weights."""

    def __init__(self, trainer=None):
        self.trainer = trainer

    def __call__(self, loss):
        self.trainer.scaler.scale(loss).backward()

    def __deepcopy__(self, memo):
        return _EarlyBackward()

    def __reduce__(self):
        return _EarlyBackward, ()


class ECRTrainer(DetectionTrainer):
    """Builds ECRDetectionModel. Set ECRTrainer.ecr (dict) before training."""

    ecr: dict = {}

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        )
        if weights:
            model.load(weights)
        if float(self.ecr.get("deg_alpha", 0)) > 0:  # ECR-D: training-only degradation head (as ECR-B04)
            from .degradation_head import DegHead
            model.deg_head = DegHead([seq[0].conv.in_channels for seq in model.model[-1].cv2])
        model.__class__ = ECRDetectionModel
        model.ecr = dict(self.ecr)
        model.ecr["corr_scale"] = getattr(self.args, "imgsz", 640) / 640  # corruption strengths are defined at 640 px
        model.criterion = None
        if getattr(self.args, "imgsz", 640) > 640:  # both views at once need about 17 GB at 960 px, batch 16
            model.early_backward = _EarlyBackward(self)
        return model
