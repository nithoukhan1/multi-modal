"""Unit tests for ECR-B04 (training-only degradation predictor)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("ultralytics")
from ecr_frac.degradation_head import NONE_ID, DegDetectionModel, DegHead, LabelledCorruptAug  # noqa: E402


def test_labelled_aug_records_type_and_strength():
    np.random.seed(0)
    aug = LabelledCorruptAug(p=0.5)
    img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    types = []
    for _ in range(100):
        out = aug({"img": img.copy()})
        t, s = out["deg"].tolist()
        assert 0 <= s <= 1 and int(t) in range(NONE_ID + 1)
        if int(t) == NONE_ID:
            assert np.array_equal(out["img"], img) and s == 0
        types.append(int(t))
    assert NONE_ID in types and len(set(types)) >= 4


def test_deg_loss_backward_reaches_head():
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    chs = [seq[0].conv.in_channels for seq in m.model[-1].cv2]
    m.__class__ = DegDetectionModel
    m.deg_head = DegHead(chs)
    m.criterion = None
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    m.train()
    batch = {"img": torch.rand(2, 3, 640, 640), "batch_idx": torch.tensor([0., 1.]),
             "cls": torch.tensor([[8.], [6.]]), "bboxes": torch.tensor([[.3, .3, .1, .1], [.6, .6, .15, .1]]),
             "deg": torch.tensor([[1., 0.4], [4., 0.0]])}
    loss, items = m.loss(batch)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in m.deg_head.parameters())
    m.eval()
    with torch.no_grad():
        _, preds = m(batch["img"])
        a, _ = m.loss(batch, preds)  # validation path: no auxiliary term, vector loss as standard
    assert a.shape[-1] == 3
