"""MFDetect: Ultralytics Detect head with a factorized (or control) classification branch.

Modes
  mf        : 13 (variant-dependent) factor logits -> composed 10 class pseudo-logits   (M1, A1-A5, S1, S2, R1, W1)
  flat_aux  : standard 10 logits + extra group logits used only by an auxiliary loss   (H1)
  flat_la   : standard 10 logits, + tau*log(class prior) during training             (L3)
  flat      : standard head; only the loss changes (class-weighted / focal BCE)       (L1, L2)

The head is created by "surgery" on a built and pretrained-loaded Detect module (see model.py).
Box branch, strides, anchors, DFL and inference decoding are untouched.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
from ultralytics.nn.modules.head import Detect

from . import HEALTHY_ID
import torch.nn.functional as F

from .compose import compose, compose_logprob, logprob_to_logit
from .taxonomy import TRAIN_COUNTS, Taxonomy


class MFDetect(Detect):
    """Detect head with MF scoring. Do not instantiate directly; use MFDetect.from_detect()."""

    @classmethod
    def from_detect(cls, old: Detect, mode: str, tax: Taxonomy | None, tau: float = 0.0,
                    lambda_a: float = 0.0, loss_kind: str = "bce", focal_gamma: float = 1.5) -> "MFDetect":
        if getattr(old, "one2one_cv2", None) is not None:
            raise NotImplementedError("end-to-end (NMS-free) heads are not supported")
        head = copy.deepcopy(old)
        head.__class__ = cls
        head.mode, head.tax, head.tau, head.lambda_a = mode, tax, float(tau), float(lambda_a)
        head.loss_kind, head.focal_gamma = loss_kind, float(focal_gamma)
        if mode == "mf":
            head.nf = tax.n_factors
        elif mode == "mf_dec":  # MF-YOLO v2: flat logits (assignment, boxes) + factor logits (ranking)
            head.nf = head.nc + tax.n_factors
        elif mode == "flat_aux":
            head.nf = head.nc + tax.nG
        else:
            head.nf = head.nc
        counts = torch.tensor([TRAIN_COUNTS[c] for c in range(head.nc)], dtype=torch.float32)
        head.log_prior_cls = (counts / counts.sum()).log()
        if head.nf != head.nc:
            for seq in head.cv3:
                last = seq[-1]
                seq[-1] = nn.Conv2d(last.in_channels, head.nf, 1).to(last.weight.device)
        head._init_cls_bias()
        return head

    def _init_cls_bias(self):
        """Prior-matched biases so early training is stable (see notes/06, Part C5)."""
        for i, seq in enumerate(self.cv3):
            b = seq[-1].bias.data
            n_cells = (640 / float(self.stride[i])) ** 2 if float(self.stride[i]) > 0 else 6400.0
            p_any = min(5.0 / n_cells, 0.5)  # ~5 objects per image spread over the grid (Ultralytics rule)
            if self.mode == "mf_dec":
                t = self.tax
                b[: self.nc] = math.log(p_any / self.nc)
                o = self.nc
                b[o + t.sl_root.start] = math.log(p_any * 0.9)
                b[o + t.sl_healthy.start] = math.log(p_any * 0.1)
                b[o + t.sl_group.start:o + t.sl_group.stop] = t.log_prior_group.to(b)
                b[o + t.sl_pattern.start:o + t.sl_pattern.stop] = t.log_prior_pattern.to(b)
                if t.has_disp:
                    b[o + t.sl_disp.start] = t.disp_prior_logit
            elif self.mode == "mf":
                t = self.tax
                b[t.sl_root] = math.log(p_any * 0.9)
                b[t.sl_healthy] = math.log(p_any * 0.1)
                b[t.sl_group] = t.log_prior_group.to(b) if t.use_root else math.log(p_any)
                b[t.sl_pattern] = t.log_prior_pattern.to(b)
                if t.has_disp:
                    b[t.sl_disp] = t.disp_prior_logit
            else:
                b[: self.nc] = math.log(p_any / self.nc)
                if self.mode == "flat_aux":
                    b[self.nc:] = self.tax.log_prior_group.to(b)

    def bias_init(self):  # called by Ultralytics only when building from YAML; keep MF-aware
        self._init_cls_bias()

    def forward_head(self, x, box_head=None, cls_head=None):
        if box_head is None or cls_head is None:
            return {}
        bs = x[0].shape[0]
        boxes = torch.cat([box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        raw = torch.cat([cls_head[i](x[i]).view(bs, self.nf, -1) for i in range(self.nl)], dim=-1)
        tau = self.tau if self.training else 0.0
        if self.mode == "mf_dec":
            flat = raw[:, : self.nc]
            factors = raw[:, self.nc:]
            if self.training:
                scores = flat  # task-aligned assignment and box learning use the standard class branch
            else:  # ranking: geometric mean of flat and composed (factorized) probabilities
                lp = compose_logprob(factors.float(), self.tax, tau=0.0)
                lmix = 0.5 * (F.logsigmoid(flat.float()) + lp)
                scores = logprob_to_logit(lmix).to(raw.dtype)
            return {"boxes": boxes, "scores": scores, "feats": x, "factors": factors,
                    "mf_scores": compose(factors, self.tax, tau=tau) if self.training else None}
        if self.mode == "mf":
            scores = compose(raw, self.tax, tau=tau).to(raw.dtype)
        elif self.mode == "flat_aux":
            scores = raw[:, : self.nc]
        elif self.mode == "flat_la" and tau:
            scores = raw + tau * self.log_prior_cls.to(raw.device, raw.dtype).view(1, -1, 1)
        else:
            scores = raw
        return {"boxes": boxes, "scores": scores, "feats": x, "factors": raw}
