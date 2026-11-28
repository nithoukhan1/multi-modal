"""Factor logits -> 10 class log-probabilities -> pseudo-logits (see notes/06, Parts B and C)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import HEALTHY_ID
from .taxonomy import Taxonomy

LOGP_MIN = -60.0  # floor for log-probabilities (keeps pseudo-logits finite)


def factor_logprobs(factors: torch.Tensor, tax: Taxonomy, tau: float = 0.0) -> dict:
    """Per-factor log-probabilities.

    factors: (B, F, A) raw logits. tau > 0 adds tau * log(prior) to group/pattern logits (logit adjustment,
    training only). Returns dict of tensors shaped (B, k, A).
    """
    f = factors.float()
    dev = f.device
    out = {"root": F.logsigmoid(f[:, tax.sl_root]), "healthy": F.logsigmoid(f[:, tax.sl_healthy])}
    zg = f[:, tax.sl_group]
    zp = f[:, tax.sl_pattern]
    if tau:
        zg = zg + tau * tax.log_prior_group.to(dev).view(1, -1, 1)
        zp = zp + tau * tax.log_prior_pattern.to(dev).view(1, -1, 1)
    # A1 (no root): groups are independent sigmoids; otherwise a softmax over groups
    out["group"] = F.logsigmoid(zg) if not tax.use_root else F.log_softmax(zg, dim=1)
    out["pattern"] = torch.cat([F.log_softmax(zp[:, s:e], dim=1) for s, e in tax.group_slices], dim=1)
    if tax.has_disp:
        zd = f[:, tax.sl_disp]
        out["disp1"], out["disp0"] = F.logsigmoid(zd), F.logsigmoid(-zd)
    return out


def compose_logprob(factors: torch.Tensor, tax: Taxonomy, tau: float = 0.0) -> torch.Tensor:
    """(B, F, A) factor logits -> (B, 10, A) class log-probabilities."""
    lp = factor_logprobs(factors, tax, tau)
    dev = factors.device
    frac = [c for c in range(10) if c != HEALTHY_ID]
    fi = torch.tensor(frac, device=dev)
    g = tax.cls_group.to(dev)[fi]
    p = tax.cls_pattern.to(dev)[fi]
    logp = lp["group"].index_select(1, g) + lp["pattern"].index_select(1, p)
    if tax.use_root:
        logp = logp + lp["root"]
    if tax.has_disp:
        d = tax.cls_disp.to(dev)[fi].view(1, -1, 1)
        logp = logp + torch.where(d == 1, lp["disp1"], torch.where(d == 0, lp["disp0"], torch.zeros_like(lp["disp1"])))
    B, _, A = factors.shape
    out = factors.new_empty((B, 10, A), dtype=torch.float32)
    out[:, fi] = logp
    out[:, HEALTHY_ID] = lp["healthy"][:, 0]
    return out


def logprob_to_logit(logp: torch.Tensor) -> torch.Tensor:
    """Pseudo-logit l with sigmoid(l) == exp(logp): l = log p - log(1 - p), computed stably."""
    logp = logp.clamp(min=LOGP_MIN, max=-1e-7)
    return logp - torch.log(-torch.expm1(logp))


def compose(factors: torch.Tensor, tax: Taxonomy, tau: float = 0.0) -> torch.Tensor:
    """(B, F, A) factor logits -> (B, 10, A) pseudo-logits for the standard YOLO pipeline."""
    return logprob_to_logit(compose_logprob(factors, tax, tau))
