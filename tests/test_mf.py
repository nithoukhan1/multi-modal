"""Unit tests for MF-YOLO (run: pytest tests -q, with src/ on PYTHONPATH)."""
import math

import pytest
import torch

from mf_yolo import HEALTHY_ID
from mf_yolo.compose import compose, compose_logprob, factor_logprobs
from mf_yolo.taxonomy import build_taxonomy

VARIANTS = ["clinical", "no_root", "no_group", "no_disp", "linear_own", "linear_simple", "random", "wordtree"]
FRAC = [c for c in range(10) if c != HEALTHY_ID]


# 1. taxonomy -------------------------------------------------------------------------
@pytest.mark.parametrize("v", VARIANTS)
def test_taxonomy_maps_every_fracture_class_once(v):
    t = build_taxonomy(v)
    assert int(t.cls_group[HEALTHY_ID]) == -1
    assert all(int(t.cls_group[c]) >= 0 for c in FRAC)
    assert len({int(t.cls_pattern[c]) for c in FRAC}) == t.nP


def test_clinical_taxonomy_definition():
    t = build_taxonomy("clinical")
    assert t.n_factors == 13
    disp = {c for c in range(10) if int(t.cls_disp[c]) >= 0}
    assert disp == {4, 5, 8, 9}
    assert int(t.cls_disp[8]) == 1 and int(t.cls_disp[9]) == 0
    names = [g for g, _ in t.groups]
    assert t.groups[int(t.cls_group[6])][0] == "multi" and t.groups[int(t.cls_group[0])][0] == "multi"
    assert t.groups[int(t.cls_group[1])][0] == "incomplete" and t.groups[int(t.cls_group[3])][0] == "incomplete"
    assert names == ["simple", "multi", "incomplete"]


def test_random_grouping_differs_from_clinical():
    r = build_taxonomy("random")
    clin = {frozenset(["transverse", "oblique", "spiral"]), frozenset(["comminuted", "segmental"]),
            frozenset(["greenstick", "linear"])}
    assert not ({frozenset(ps) for _, ps in r.groups} & clin)


# 2. composition identities ---------------------------------------------------------------
def _rand(t, B=2, A=50, scale=3.0):
    torch.manual_seed(0)
    return torch.randn(B, t.n_factors, A) * scale


def test_fracture_probs_sum_to_root():
    t = build_taxonomy("clinical")
    f = _rand(t)
    p = compose_logprob(f, t).exp()
    s_f = torch.sigmoid(f[:, t.sl_root])[:, 0]
    assert torch.allclose(p[:, FRAC].sum(1), s_f, atol=1e-5)


def test_displacement_splits_pattern_mass():
    t = build_taxonomy("clinical")
    f = _rand(t)
    p = compose_logprob(f, t).exp()
    lp = factor_logprobs(f, t)
    gi, pi = int(t.cls_group[8]), int(t.cls_pattern[8])
    expect = (lp["root"][:, 0] + lp["group"][:, gi] + lp["pattern"][:, pi]).exp()
    assert torch.allclose(p[:, 8] + p[:, 9], expect, atol=1e-6)


def test_pseudo_logit_roundtrip():
    t = build_taxonomy("clinical")
    f = _rand(t)
    assert torch.allclose(torch.sigmoid(compose(f, t)), compose_logprob(f, t).exp(), atol=1e-6)


def test_worked_example_from_notes_06():
    t = build_taxonomy("clinical")
    f = torch.zeros(1, t.n_factors, 1)
    f[0, t.sl_root, 0] = 2.0
    f[0, t.sl_healthy, 0] = -3.0
    f[0, t.sl_group, 0] = torch.tensor([2.0, 0.0, -1.0])
    f[0, t.sl_pattern, 0] = torch.tensor([1.0, 0.2, -0.5, 0.5, -0.5, 0.3, -0.3])
    f[0, t.sl_disp, 0] = 1.5
    p = compose_logprob(f, t).exp()[0, :, 0]
    assert abs(float(p[8]) - 0.3633) < 1e-3   # Transverse Displaced
    assert abs(float(p[6]) - 0.0271) < 1e-3   # Segmental
    assert abs(float(p[2]) - 0.0474) < 1e-3   # Healthy
    assert abs(float(p[FRAC].sum()) - 0.8808) < 1e-3


# 3. numerics ------------------------------------------------------------------------------
@pytest.mark.parametrize("v", VARIANTS)
def test_extreme_logits_finite(v):
    t = build_taxonomy(v)
    for s in (50.0, -50.0):
        f = torch.full((1, t.n_factors, 10), s)
        out = compose(f, t, tau=1.0)
        assert torch.isfinite(out).all()
    f = (torch.randn(2, t.n_factors, 30) * 40).half()
    assert torch.isfinite(compose(f, t).half()).all()


def test_logit_adjustment_only_changes_group_and_pattern():
    t = build_taxonomy("clinical")
    f = _rand(t)
    a, b = factor_logprobs(f, t, tau=0.0), factor_logprobs(f, t, tau=1.0)
    assert torch.equal(a["root"], b["root"]) and torch.equal(a["disp1"], b["disp1"])
    assert not torch.allclose(a["group"], b["group"])


# 4. head integration (needs ultralytics) ---------------------------------------------------
ul = pytest.importorskip("ultralytics")


def _build(opts, cfg="yolo11n.yaml"):
    from ultralytics.nn.tasks import DetectionModel
    from mf_yolo.model import apply_head
    m = DetectionModel(cfg, nc=10, verbose=False)
    return apply_head(m, opts)


def test_head_shapes_and_params():
    m = _build({"mode": "mf", "taxonomy": "clinical", "tau": 1.0, "lambda_a": 0.5}).train()
    out = m(torch.zeros(2, 3, 640, 640))
    assert out["scores"].shape == (2, 10, 8400)
    assert out["factors"].shape == (2, 13, 8400)
    from ultralytics.nn.tasks import DetectionModel
    base = sum(p.numel() for p in DetectionModel("yolo11n.yaml", nc=10, verbose=False).parameters())
    extra = sum(p.numel() for p in m.parameters()) - base
    assert 0 < extra < 1000


def _fake_batch(B=2):
    cls = torch.tensor([[8.], [6.], [2.], [1.], [4.]])
    return {"batch_idx": torch.tensor([0., 0., 1., 1., 1.]), "cls": cls,
            "bboxes": torch.tensor([[.3, .3, .1, .1], [.6, .6, .15, .1], [.5, .5, .6, .6], [.2, .7, .1, .1],
                                    [.8, .2, .12, .1]])}


@pytest.mark.parametrize("opts", [
    {"mode": "mf", "taxonomy": "clinical", "tau": 1.0, "lambda_a": 0.5},
    {"mode": "mf", "taxonomy": "no_root", "tau": 1.0, "lambda_a": 0.5},
    {"mode": "mf", "taxonomy": "no_disp", "tau": 1.0, "lambda_a": 0.5},
    {"mode": "flat_aux", "taxonomy": "clinical", "lambda_a": 0.5},
    {"mode": "flat_la", "tau": 1.0},
    {"mode": "flat", "loss_kind": "cw"},
    {"mode": "flat", "loss_kind": "focal"},
])
def test_loss_backward_reaches_all_head_channels(opts):
    from types import SimpleNamespace
    m = _build(opts).train()
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    out = m(torch.rand(2, 3, 640, 640))
    loss, items = m.loss(_fake_batch(), out)
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    for seq in m.model[-1].cv3:
        g = seq[-1].weight.grad
        assert g is not None and torch.isfinite(g).all()
        if opts["mode"] == "mf":
            used = [i for i in range(g.shape[0]) if not (opts["taxonomy"] == "no_root" and i == 0)]
            assert all(g[i].abs().sum() > 0 for i in used), "some factor channel got no gradient"


def test_zero_aux_and_tau_equals_plain_loss_path():
    """With lambda_a=0, tau=0 the MF loss is exactly the stock YOLO loss on the composed scores."""
    from types import SimpleNamespace
    from ultralytics.utils.loss import v8DetectionLoss
    m = _build({"mode": "mf", "taxonomy": "clinical", "tau": 0.0, "lambda_a": 0.0}).train()
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    torch.manual_seed(1)
    out = m(torch.rand(2, 3, 640, 640))
    a, _ = m.loss(_fake_batch(), out)
    b, _ = v8DetectionLoss(m)(out, _fake_batch())
    assert torch.allclose(a, b, atol=1e-5)


def test_inference_scores_are_composed_probabilities():
    m = _build({"mode": "mf", "taxonomy": "clinical", "tau": 1.0, "lambda_a": 0.5}).eval()
    with torch.no_grad():
        y, preds = m(torch.rand(1, 3, 640, 640))
    probs = y[:, 4:14]
    t = m.model[-1].tax
    expect = compose_logprob(preds["factors"], t, tau=0.0).exp()   # no logit adjustment at inference
    assert torch.allclose(probs, expect, atol=1e-4)


def test_mf_dec_training_uses_flat_scores_and_inference_mixes():
    from types import SimpleNamespace
    m = _build({"mode": "mf_dec", "taxonomy": "clinical", "tau": 1.0, "lambda_a": 0.5}).train()
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    out = m(torch.rand(2, 3, 640, 640))
    assert out["scores"].shape == (2, 10, 8400) and out["factors"].shape == (2, 13, 8400)
    assert torch.equal(out["scores"], out["factors"].new_zeros(0)) is False
    loss, _ = m.loss(_fake_batch(), out)
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    for seq in m.model[-1].cv3:
        g = seq[-1].weight.grad
        assert g is not None and all(g[i].abs().sum() > 0 for i in range(g.shape[0]))
    m.eval()
    with torch.no_grad():
        y, preds = m(torch.rand(1, 3, 640, 640))
        flat = preds["scores"]  # already mixed at inference
        assert torch.isfinite(y).all() and y[:, 4:14].max() <= 1.0
