"""Unit tests for FracEdge-YOLO (Fracture Edge-precise YOLO) modules and assembly (src/ on PYTHONPATH)."""
import copy
import io
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("ultralytics")
from fracedge.model import WAVELET_LAYERS, FracEdgeModel, apply_fracedge  # noqa: E402
from fracedge.modules import BorderRefine, WaveletDown, alpha_ciou, haar_dwt  # noqa: E402

FULL = dict(wavelet=True, inject=True, border=True, alpha_iou=True, alpha=3.0, k=5, m=9, step=2.0, topk=300)
VARIANTS = [dict(alpha_iou=True), dict(wavelet=True, inject=True), dict(border=True, alpha_iou=True),
            dict(border=True), FULL]


def _base(seed=0):
    from ultralytics.nn.tasks import DetectionModel
    torch.manual_seed(seed)
    return DetectionModel("yolo11n.yaml", nc=10, verbose=False)


def _model(cfg):
    m = apply_fracedge(_base(), cfg)
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    return m


def _batch():
    return {"img": torch.rand(2, 3, 640, 640), "batch_idx": torch.tensor([0., 0., 1.]),
            "cls": torch.tensor([[8.], [2.], [6.]]),
            "bboxes": torch.tensor([[.30, .30, .10, .20], [.5, .5, .8, .8], [.60, .60, .15, .10]])}


# ------------------------------------------------------------------ modules
def test_haar_is_lossless_and_halves():
    x = torch.randn(2, 3, 16, 16)
    y = haar_dwt(x)
    assert y.shape == (2, 12, 8, 8)
    assert torch.allclose((x ** 2).sum(), (y ** 2).sum(), atol=1e-4)  # orthonormal transform keeps energy


def test_alpha_ciou_matches_ciou_and_orders():
    from ultralytics.utils.metrics import bbox_iou
    a = torch.tensor([[10., 10., 50., 60.], [0., 0., 20., 20.]])
    b = torch.tensor([[12., 8., 52., 63.], [5., 5., 30., 22.]])
    assert torch.allclose(alpha_ciou(a, b, 1.0), bbox_iou(a, b, xywh=False, CIoU=True).squeeze(-1), atol=1e-5)
    same = alpha_ciou(a, a, 3.0)
    assert torch.allclose(same, torch.ones(2), atol=1e-4) and (alpha_ciou(a, b, 3.0) < same).all()


def test_border_refine_starts_neutral_and_moves_with_targets():
    brh = BorderRefine(64, 64)
    feat = torch.randn(1, 32, 160, 160)
    boxes = torch.tensor([[100., 120., 180., 200.], [300., 300., 340., 360.]])
    logits, ref = brh(feat, boxes, torch.zeros(2, dtype=torch.long), (640, 640))
    assert logits.shape == (2, 4, 9) and torch.allclose(ref, boxes)          # zero-init: no move
    tgt = boxes + torch.tensor([[-3., 2., 5., -7.], [1., 1., -1., -1.]])
    d = brh.edge_targets(boxes, tgt)
    assert torch.allclose(d, torch.tensor([[3., -2., 5., -7.], [-1., -1., -1., -1.]]))
    pts = brh.sample_points(boxes)                                             # left edge profile x = x1 - s
    assert torch.allclose(pts[0, 0, 0, :, 0], 100 - brh.s)
    loss = brh.edge_loss(logits, d)
    assert loss.shape == (2, 4) and torch.isfinite(loss).all()


# ------------------------------------------------------------------ assembly
def test_full_model_starts_equal_to_yolo11n():
    base = _base().eval()
    fe = apply_fracedge(copy.deepcopy(base), FULL).eval()
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        yb, yf = base(x)[0], fe(x)[0]
    assert torch.allclose(yb, yf, atol=1e-4)
    assert sum(isinstance(fe.model[i], WaveletDown) for i in WAVELET_LAYERS) == 4


@pytest.mark.parametrize("cfg", VARIANTS)
def test_variants_forward_backward(cfg):
    m = _model(cfg).train()
    out = m(torch.rand(2, 3, 640, 640))
    assert out["scores"].shape == (2, 10, 8400)
    loss, items = m.loss(_batch())
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    if cfg.get("border"):
        assert m.brh.head[-1].weight.grad is not None and m.brh.head[-1].weight.grad.abs().sum() > 0
        assert m.criterion.brh is None  # module reference not kept
    if cfg.get("wavelet"):
        assert m.model[3].bn.weight.grad.abs().sum() > 0
    if cfg.get("inject"):
        assert m.inject.bn.weight.grad.abs().sum() > 0


def test_eval_loss_and_reload():
    m = _model(FULL).eval()
    with torch.no_grad():
        preds = m(torch.rand(2, 3, 640, 640))
        loss, _ = m.loss(_batch(), preds)  # validator path
    assert torch.isfinite(loss).all()
    buf = io.BytesIO()
    torch.save(m, buf)
    buf.seek(0)
    m2 = torch.load(buf, weights_only=False).eval()
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        assert torch.allclose(m(x)[0], m2(x)[0], atol=1e-5)


def test_half_precision_fused_inference():
    """Ultralytics' final validation runs the fused model in fp16 (Kaggle T4)."""
    m = _model(FULL).eval()
    torch.nn.init.normal_(m.brh.head[-1].weight, std=0.1)  # make the refinement active
    if torch.cuda.is_available():
        m, x = m.cuda().half(), torch.rand(1, 3, 640, 640, device="cuda").half()
    else:
        m, x = m.to(torch.bfloat16), torch.rand(1, 3, 640, 640).to(torch.bfloat16)
    m.fuse(verbose=False)
    with torch.no_grad():
        y, _ = m(x)
    assert torch.isfinite(y.float()).all()


def test_parameter_overhead_is_small():
    base = sum(p.numel() for p in _base().parameters())
    full = sum(p.numel() for p in _model(FULL).parameters())
    assert full > base and (full - base) / base < 0.10


# ------------------------------------------------------------------ version 2 (loss balance)
V2 = dict(FULL, loss_norm="yolo", alpha_schedule="linear")


def test_alpha_schedule_ramps_from_ciou():
    m = _model(V2).train()
    m.loss(_batch())
    c = m.criterion
    c.progress = 0.0
    assert c.current_alpha() == 1.0
    c.progress = 0.5
    assert abs(c.current_alpha() - 2.0) < 1e-6
    c.progress = 1.0
    assert c.current_alpha() == 3.0
    m.train_progress = 0.0
    m.loss(_batch())
    assert m.criterion.last_edge["alpha"] == 1.0


def test_v2_edge_losses_use_yolo_normalisation():
    torch.manual_seed(0)
    m = _model(V2).train()
    m.train_progress = 0.0
    loss, _ = m.loss(_batch())
    e = m.criterion.last_edge
    # weighted by target scores / their sum: same scale as YOLO's own terms (finite, positive)
    assert e["refined_iou_loss"] > 0 and e["edge_loss"] > 0 and torch.isfinite(loss).all()
    torch.manual_seed(0)
    m1 = _model(FULL).train()  # version 1 (mean over positives)
    m1.loss(_batch())
    assert m1.criterion.last_edge["alpha"] == 3.0
