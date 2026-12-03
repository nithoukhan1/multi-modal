"""Assemble FracEvi-YOLO by surgery on an Ultralytics YOLO11n DetectionModel.

Switches (cfg["fracevi"]): ask (Module A), evidence (Module D), egf (Module B, needs D), quality (Module C),
k (strip length), lambda_e (evidence loss weight), sigma_scale (evidence target width).
Layer indices follow ultralytics/cfg/models/11/yolo11.yaml.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.block import C3k, C3k2
from ultralytics.nn.modules.conv import Concat
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK

from mf_yolo.compose import logprob_to_logit
from mf_yolo.feh import evidence_heatmap, focal_heat_loss
from .modules import EGF, ASKBottleneck, EvidenceHead, QualityNet

ASK_LAYERS = (6, 8)          # backbone C3k2 blocks at P4 and P5
EVIDENCE_LAYERS = (4, 6)     # backbone P3, P4 outputs
EGF_LAYERS = {12: 6, 15: 4, 18: 6, 21: 6}  # neck Concat layer -> evidence source layer (resized as needed)


class QDetect(Detect):
    """Detect head whose class probabilities are multiplied by a distribution-guided localisation quality."""

    def forward_head(self, x, box_head=None, cls_head=None):
        out = super().forward_head(x, box_head, cls_head)
        if not out:
            return out
        q = self.qnet(out["boxes"])  # (B,1,A) logits
        logp = F.logsigmoid(out["scores"].float()) + F.logsigmoid(q.float())
        out["scores"] = logprob_to_logit(logp).to(out["scores"].dtype)
        out["quality"] = q
        return out


def apply_fracevi(model: DetectionModel, cfg: dict) -> "FracEviModel":
    if cfg.get("egf") and not cfg.get("evidence"):
        raise ValueError("Module B (egf) needs Module D (evidence)")
    k = int(cfg.get("k", 11))
    if cfg.get("ask"):
        for li in ASK_LAYERS:
            layer = model.model[li]
            assert isinstance(layer, C3k2), f"layer {li} is {type(layer).__name__}, expected C3k2"
            for blk in layer.m:
                seq = blk.m if isinstance(blk, C3k) else None
                if seq is None:
                    raise NotImplementedError("ASK expects C3k inner blocks (YOLO11 n/s)")
                for j in range(len(seq)):
                    c = seq[j].cv1.conv.in_channels
                    seq[j] = ASKBottleneck(c, k)
    if cfg.get("evidence"):
        chs = {li: model.model[li].cv2.conv.out_channels for li in EVIDENCE_LAYERS}
        model.evidence_heads = torch.nn.ModuleDict({str(li): EvidenceHead(chs[li]) for li in EVIDENCE_LAYERS})
    if cfg.get("egf"):
        for li in EGF_LAYERS:
            old = model.model[li]
            assert isinstance(old, Concat), f"layer {li} is {type(old).__name__}, expected Concat"
            new = EGF(old.d)
            for a in ("f", "i", "type", "np"):
                if hasattr(old, a):
                    setattr(new, a, getattr(old, a))
            model.model[li] = new
    if cfg.get("quality"):
        det = model.model[-1]
        det.__class__ = QDetect
        det.qnet = QualityNet(det.reg_max)
    model.__class__ = FracEviModel
    model.fracevi_cfg = dict(cfg)
    model.criterion = None
    return model


class FracEviModel(DetectionModel):
    fracevi_cfg: dict = {}

    def _predict_once(self, x, profile=False, embed=None):
        if embed:
            return super()._predict_once(x, profile, embed)
        cfg = self.fracevi_cfg
        y, evid = [], {}
        heads = getattr(self, "evidence_heads", None)
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if isinstance(m, EGF):
                m.evidence = torch.sigmoid(evid[EGF_LAYERS[m.i]].float()) if str(EGF_LAYERS[m.i]) in (heads or {}) else None
            x = m(x)
            y.append(x if m.i in self.save else None)
            if heads is not None and str(m.i) in heads:
                evid[m.i] = heads[str(m.i)](x)
        self.evidence_logits = [evid[li] for li in EVIDENCE_LAYERS if li in evid]
        return x

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        train_aux = preds is None and self.training and getattr(self, "evidence_heads", None) is not None
        if preds is None:
            preds = self.forward(batch["img"])
        loss, items = self.criterion(preds, batch)
        if not train_aux:
            return loss, items
        bs = batch["img"].shape[0]
        le = 0.0
        for o in self.evidence_logits:
            t = evidence_heatmap(batch, bs, o.shape[2], o.shape[3], self.fracevi_cfg.get("sigma_scale", 0.25), o.device)
            le = le + focal_heat_loss(o, t)
        le = le / max(len(self.evidence_logits), 1)
        self.last_evidence_loss = float(le.detach())
        return loss.sum() + self.fracevi_cfg.get("lambda_e", 0.5) * le * bs, items


class FracEviTrainer(DetectionTrainer):
    """Set FracEviTrainer.fracevi = {...} before training."""

    fracevi: dict = {}

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        if weights:
            model.load(weights)
        return apply_fracevi(model, self.fracevi)
