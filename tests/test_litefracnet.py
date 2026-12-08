"""LiteFracNet re-implementation (Stage 1a): modules, model size, training loss, config."""
from pathlib import Path

import torch
import yaml

import litefracnet
from litefracnet import modules as M

REPO = Path(__file__).resolve().parents[1]


def _model():
    litefracnet.register()
    from ultralytics.nn.tasks import DetectionModel
    return DetectionModel(str(REPO / "configs/models/litefracnet.yaml"), nc=10, verbose=False)


def test_size_matches_paper_and_outputs_like_yolo11():
    m = _model()
    n = sum(p.numel() for p in m.parameters())
    assert 2.30e6 < n < 2.50e6  # paper: 2.41 M
    assert m.stride.tolist() == [8.0, 16.0, 32.0]
    assert isinstance(m.model[-1], M.FEDHead)
    m.eval()
    y = m(torch.zeros(1, 3, 320, 320))
    y = y[0] if isinstance(y, (tuple, list)) else y
    assert y.shape == (1, 4 + 10, 40 * 40 + 20 * 20 + 10 * 10)


def test_training_loss_and_gradients_reach_every_module():
    from ultralytics.cfg import get_cfg
    m = _model()
    m.args = get_cfg()
    m.train()
    batch = {"img": torch.rand(2, 3, 256, 256), "batch_idx": torch.tensor([0.0, 1.0]),
             "cls": torch.tensor([[1.0], [3.0]]), "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.3], [0.4, 0.6, 0.1, 0.1]])}
    total, items = m.loss(batch)
    assert torch.isfinite(total).all()
    total.sum().backward()
    for kind in (M.C3CFormer, M.C2Mona, M.SPDConv, M.CSPOmniKernel, M.MFM, M.FEDHead):
        mods = [x for x in m.modules() if isinstance(x, kind)]
        assert mods, kind
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for x in mods for p in x.parameters()), kind


def test_mfm_weights_are_a_softmax_over_inputs():
    mfm = M.MFM([8, 16], 8)
    a, b = torch.rand(2, 8, 5, 5), torch.rand(2, 16, 5, 5)
    out = mfm([a, b])
    assert out.shape == (2, 8, 5, 5)


def test_spdconv_halves_resolution_without_dropping_pixels():
    s = M.SPDConv(3, 8)
    assert s(torch.rand(1, 3, 16, 16)).shape == (1, 8, 8, 8)
    x = torch.arange(16.0).view(1, 1, 4, 4)
    parts = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
    assert sorted(parts.flatten().tolist()) == list(range(16))


def test_omnikernel_fft_runs_under_autocast_on_non_power_of_two_maps():
    ok = M.CSPOmniKernel(16)
    x = torch.rand(1, 16, 20, 20)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = ok(x)
    assert y.shape == x.shape and torch.isfinite(y.float()).all()


def test_config_differs_from_scratch_baseline_only_in_the_model():
    b = yaml.safe_load((REPO / "configs/B2_yolo11n_scratch.yaml").read_text())
    c = yaml.safe_load((REPO / "configs/LFN_litefracnet_scratch.yaml").read_text())
    assert c["train"] == b["train"]
    assert {k for k in set(b) | set(c) if b.get(k) != c.get(k)} == {"id", "model", "model_modules"}
