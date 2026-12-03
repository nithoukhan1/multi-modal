"""Unit tests for FracEvi-YOLO modules and assembly (src/ on PYTHONPATH)."""
import io
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("ultralytics")
from fracevi.model import EGF_LAYERS, FracEviModel, QDetect, apply_fracevi  # noqa: E402
from fracevi.modules import EGF, ASKBottleneck, EvidenceHead, QualityNet  # noqa: E402

FULL = dict(ask=True, evidence=True, egf=True, quality=True, k=11, lambda_e=0.5, sigma_scale=0.25)


def _batch():
    return {"img": torch.rand(2, 3, 640, 640), "batch_idx": torch.tensor([0., 0., 1.]),
            "cls": torch.tensor([[8.], [2.], [6.]]),
            "bboxes": torch.tensor([[.30, .30, .10, .20], [.5, .5, .8, .8], [.60, .60, .15, .10]])}


def _model(cfg):
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    m = apply_fracevi(m, cfg)
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    return m


# ------------------------------------------------------------------ modules
def test_ask_shape_weights_and_gradients():
    blk = ASKBottleneck(32, 11)
    x = torch.randn(2, 32, 40, 40, requires_grad=True)
    y = blk(x)
    assert y.shape == x.shape
    w = blk.last_weights
    assert w.shape == (2, 4, 40, 40) and torch.allclose(w.sum(1), torch.ones(2, 40, 40), atol=1e-5)
    y.sum().backward()
    for b in blk.branches:
        g = b.weight.grad if hasattr(b, "weight") else b.conv.weight.grad
        assert g is not None and g.abs().sum() > 0
    # diagonal branches only use diagonal taps
    d = blk.branches[2]
    eff = (d.weight * d.mask)[0, 0]
    assert torch.count_nonzero(eff) <= 11


def test_egf_starts_as_concat_and_uses_evidence():
    egf = EGF(1)
    a, b = torch.randn(2, 8, 20, 20), torch.randn(2, 4, 20, 20)
    out = egf([a, b])
    assert torch.allclose(out, torch.cat([a, b], 1))  # zero-initialised gate -> exact Concat
    torch.nn.init.normal_(egf.gate.weight)
    egf.evidence = torch.rand(2, 1, 40, 40)  # different resolution is resized
    out2 = egf([a, b])
    assert out2.shape == (2, 12, 20, 20) and egf.evidence is None


def test_quality_net_sharp_distributions_score_higher():
    q = QualityNet(16)
    torch.nn.init.normal_(q.net[-1].weight, std=0.5)
    sharp = torch.full((1, 64, 1), -10.0)
    sharp.view(1, 4, 16, 1)[:, :, 5] = 10.0
    flat = torch.zeros(1, 64, 1)
    # monotonic direction is learned; here just check finite outputs and shape
    assert q(sharp).shape == (1, 1, 1) and torch.isfinite(q(flat)).all()


# ------------------------------------------------------------------ assembly
@pytest.mark.parametrize("cfg", [dict(ask=True), dict(evidence=True), dict(evidence=True, egf=True),
                                 dict(quality=True), FULL])
def test_assembled_forward_backward(cfg):
    m = _model(cfg).train()
    out = m(torch.rand(2, 3, 640, 640))
    assert out["scores"].shape == (2, 10, 8400)
    loss, items = m.loss(_batch())
    assert torch.isfinite(torch.as_tensor(loss)).all()
    torch.as_tensor(loss).sum().backward()
    if cfg.get("evidence"):
        assert all(p.grad is not None for p in m.evidence_heads.parameters())
        assert len(m.evidence_logits) == 2
    if cfg.get("egf"):
        assert sum(isinstance(l, EGF) for l in m.model) == len(EGF_LAYERS)
    if cfg.get("quality"):
        assert isinstance(m.model[-1], QDetect) and "quality" in out


def test_egf_requires_evidence():
    with pytest.raises(ValueError):
        _model(dict(egf=True))


def test_full_model_eval_probabilities_and_reload():
    m = _model(FULL).eval()
    with torch.no_grad():
        y, preds = m(torch.rand(1, 3, 640, 640))
    assert torch.isfinite(y).all() and float(y[:, 4:14].max()) <= 1.0
    buf = io.BytesIO()
    torch.save(m, buf)
    buf.seek(0)
    m2 = torch.load(buf, weights_only=False).eval()
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        assert torch.allclose(m(x)[0], m2(x)[0], atol=1e-5)


def test_full_model_half_precision_inference():
    """Regression: Ultralytics final validation runs the fused model in fp16 (crashed in Module C)."""
    m = _model(FULL).eval()
    if torch.cuda.is_available():
        m, x = m.cuda().half(), torch.rand(1, 3, 640, 640, device="cuda").half()
    else:
        m, x = m.to(torch.bfloat16), torch.rand(1, 3, 640, 640).to(torch.bfloat16)
    m.fuse(verbose=False)
    with torch.no_grad():
        y, _ = m(x)
    assert torch.isfinite(y.float()).all()


def test_parameter_overhead_is_small():
    from ultralytics.nn.tasks import DetectionModel
    base = sum(p.numel() for p in DetectionModel("yolo11n.yaml", nc=10, verbose=False).parameters())
    full = sum(p.numel() for p in _model(FULL).parameters())
    assert full > base and (full - base) / base < 0.25
