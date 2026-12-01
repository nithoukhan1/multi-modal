"""Unit tests for ECR-Frac two-view consistency training (src/ on PYTHONPATH)."""
import random
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("ultralytics")
from ecr_frac.consistency import ECRDetectionModel, corrupt_gpu, make_corrupted_view  # noqa: E402
from ecr_frac.corruptions import SEEN  # noqa: E402


def _batch(B=2, H=640, W=640):
    torch.manual_seed(0)
    return {"img": torch.rand(B, 3, H, W),
            "batch_idx": torch.tensor([0., 0., 1.]),
            "cls": torch.tensor([[8.], [2.], [6.]]),
            "bboxes": torch.tensor([[.3, .3, .1, .1], [.5, .5, .8, .8], [.6, .6, .15, .1]])}


@pytest.mark.parametrize("fam", list(SEEN))
def test_gpu_corruptions(fam):
    img = torch.rand(3, 64, 80)
    for lvl in SEEN[fam]:
        out = corrupt_gpu(img, fam, lvl)
        assert out.shape == img.shape and torch.isfinite(out).all()
        assert out.min() >= -1e-5 and out.max() <= 1 + 1e-5 and not torch.allclose(out, img)


def test_region_mode_changes_only_fracture_area():
    random.seed(0)
    b = _batch()
    out, e = make_corrupted_view(b, ["region"])
    assert torch.equal(e, torch.ones(2))
    d = (out[0] - b["img"][0]).abs().sum(0)
    # far corner (outside box 0 at x 0.25-0.35, y 0.25-0.35 plus margin/feather) unchanged
    assert d[600:, 600:].max() < 1e-6 and d[180:220, 180:220].mean() > 0


def test_context_mode_keeps_fracture_area():
    random.seed(1)
    b = _batch()
    out, e = make_corrupted_view(b, ["context"])
    assert torch.equal(e, torch.zeros(2))
    d = (out[0] - b["img"][0]).abs().sum(0)
    assert d[185:215, 185:215].max() < 1e-6 and d[600:, 600:].mean() > 0


def _model(ecr):
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    m.__class__ = ECRDetectionModel
    m.ecr = ecr
    m.criterion = None
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    return m


@pytest.mark.parametrize("ecr", [
    {"modes": ["whole"], "weighting": "uniform", "lambda_loc": 1.0, "lambda_sub": 0.25},
    {"modes": ["region", "context", "whole"], "weighting": "evidence", "gamma": 1.0, "lambda_loc": 1.0, "lambda_sub": 0.25},
])
def test_two_view_loss_backward(ecr):
    random.seed(0)
    m = _model(ecr).train()
    loss, items = m.loss(_batch())
    assert torch.isfinite(loss).all() and set(items) == {"box_loss", "cls_loss", "dfl_loss"}
    loss.sum().backward()
    g = [p.grad for p in m.parameters() if p.grad is not None]
    assert len(g) > 0 and all(torch.isfinite(x).all() for x in g)
    assert "loc" in m.last_ecr


def test_validation_path_unchanged():
    """With predictions supplied (validation), the loss equals the standard YOLO loss."""
    from ultralytics.utils.loss import v8DetectionLoss
    m = _model({"modes": ["whole"], "weighting": "uniform"}).eval()
    with torch.no_grad():
        _, preds = m(_batch()["img"])
        a, _ = m.loss(_batch(), preds)
        b, _ = v8DetectionLoss(m)(preds, _batch())
    assert torch.allclose(a, b)
