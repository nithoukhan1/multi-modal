"""Unit tests for FEH-YOLO (training-only fracture-evidence heatmap supervision)."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("ultralytics")
from mf_yolo.feh import FEHDetectionModel, FEHHead, evidence_heatmap, focal_heat_loss  # noqa: E402


def _batch():
    return {"img": torch.rand(2, 3, 640, 640), "batch_idx": torch.tensor([0., 0., 1.]),
            "cls": torch.tensor([[8.], [2.], [6.]]),
            "bboxes": torch.tensor([[.30, .30, .10, .20], [.5, .5, .8, .8], [.60, .60, .15, .10]])}


def test_heatmap_peaks_and_healthy_excluded():
    b = _batch()
    t = evidence_heatmap(b, 2, 80, 80)
    assert t.shape == (2, 1, 80, 80) and float(t.max()) == 1.0
    assert int(t[0].eq(1.0).sum()) == 1 and int(t[1].eq(1.0).sum()) == 1  # Healthy box gives no peak
    assert float(t[0, 0, 24, 24]) == 1.0  # centre of box 0 at (0.30, 0.30) -> cell 24
    assert float(t[0, 0, 70, 5]) < 1e-3  # far away ~0
    # elongated box: wider spread along the long side (height 0.2 > width 0.1)
    assert float(t[0, 0, 24 + 6, 24]) > float(t[0, 0, 24, 24 + 6])


def test_focal_loss_lower_for_good_prediction():
    t = evidence_heatmap(_batch(), 2, 40, 40)
    good = torch.logit(t.clamp(1e-3, 1 - 1e-3))
    bad = torch.full_like(t, 2.0)
    assert focal_heat_loss(good, t) < focal_heat_loss(bad, t)


def test_feh_loss_trains_head_and_validation_is_standard():
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    chs = [seq[0].conv.in_channels for seq in m.model[-1].cv2]
    m.__class__ = FEHDetectionModel
    m.feh_head = FEHHead(chs[:2])
    m.feh_cfg = {"levels": [0, 1], "lambda": 0.5}
    m.criterion = None
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    m.train()
    loss, items = m.loss(_batch())
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.feh_head.parameters())
    m.eval()
    with torch.no_grad():
        _, preds = m(_batch()["img"])
        a, _ = m.loss(_batch(), preds)
    assert a.shape[-1] == 3  # standard vector loss, no auxiliary term in validation
