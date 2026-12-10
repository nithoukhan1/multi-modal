"""ECR-D (ECR-Frac + training-only degradation predictor): labels, loss, gradients, config, ECR-M unchanged."""
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

pytest.importorskip("ultralytics")
from ecr_frac.consistency import ECRDetectionModel, ECRTrainer, make_corrupted_view  # noqa: E402
from ecr_frac.degradation_head import FAMS, DegHead  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ECR_M = {"modes": ["region", "context", "whole"], "weighting": "evidence", "gamma": 1.0, "lambda_loc": 1.0,
         "lambda_sub": 0.25}


def _batch(B=2, H=320, W=320):
    torch.manual_seed(0)
    return {"img": torch.rand(B, 3, H, W), "batch_idx": torch.tensor([0., 0., 1.]),
            "cls": torch.tensor([[8.], [2.], [6.]]),
            "bboxes": torch.tensor([[.3, .3, .1, .1], [.5, .5, .8, .8], [.6, .6, .15, .1]])}


def _model(ecr, deg):
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    if deg:
        m.deg_head = DegHead([seq[0].conv.in_channels for seq in m.model[-1].cv2])
    m.__class__ = ECRDetectionModel
    m.ecr, m.criterion = ecr, None
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    return m


def test_deg_labels_and_identical_draws():
    b = _batch()
    random.seed(3); torch.manual_seed(3)
    out1, e1 = make_corrupted_view(b, ECR_M["modes"])
    random.seed(3); torch.manual_seed(3)
    out2, e2, deg = make_corrupted_view(b, ECR_M["modes"], return_deg=True)
    assert torch.equal(out1, out2) and torch.equal(e1, e2)  # ECR-M behaviour unchanged
    assert deg.shape == (2, 2) and set(deg[:, 0].long().tolist()) <= set(range(len(FAMS)))
    assert (deg[:, 1] >= 0).all() and (deg[:, 1] <= 1).all()


def test_ecr_d_loss_trains_the_degradation_head():
    random.seed(0)
    m = _model(dict(ECR_M, deg_alpha=0.5), deg=True).train()
    loss, _ = m.loss(_batch())
    assert torch.isfinite(loss).all() and m.last_deg > 0
    loss.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.deg_head.parameters())


def test_ecr_m_has_no_degradation_term():
    random.seed(0)
    m = _model(dict(ECR_M), deg=False).train()
    loss, _ = m.loss(_batch())
    assert torch.isfinite(loss).all() and not hasattr(m, "last_deg")


def test_trainer_attaches_head_only_for_ecr_d():
    t = ECRTrainer.__new__(ECRTrainer)
    t.data = {"nc": 10, "channels": 3, "names": {i: str(i) for i in range(10)}}
    t.args = SimpleNamespace()
    t.set_model_names_for_load = lambda m: m
    ECRTrainer.ecr = dict(ECR_M, deg_alpha=0.5)
    assert hasattr(t.get_model("yolo11n.yaml", verbose=False), "deg_head")
    ECRTrainer.ecr = dict(ECR_M)
    assert not hasattr(t.get_model("yolo11n.yaml", verbose=False), "deg_head")


def test_config_differs_from_ecr_m_only_in_deg_alpha():
    a = yaml.safe_load((REPO / "configs/ECR_M_ecr_frac.yaml").read_text())
    d = yaml.safe_load((REPO / "configs/ECR_D_ecr_frac_degpred.yaml").read_text())
    assert a["train"] == d["train"] and a["model"] == d["model"] and a["method"] == d["method"]
    assert {k: v for k, v in d["ecr"].items() if k != "deg_alpha"} == a["ecr"] and d["ecr"]["deg_alpha"] == 0.5
