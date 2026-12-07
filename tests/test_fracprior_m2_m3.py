"""FracPrior-YOLO M2 (subtle-fracture scale path) and M3 (noise-aware box learning)."""
from pathlib import Path

import torch
import yaml

from mf_yolo.noise_box import NoiseAwareBboxLoss, apply_noise_box, gaussian_edge_targets

REPO = Path(__file__).resolve().parents[1]


def test_m2_model_has_stride4_level_and_small_cost():
    from ultralytics.nn.tasks import DetectionModel
    base = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    m2 = DetectionModel(str(REPO / "configs/models/yolo11n-p2.yaml"), nc=10, verbose=False)
    assert m2.stride.tolist() == [4.0, 8.0, 16.0, 32.0]
    n0, n2 = (sum(p.numel() for p in m.parameters()) for m in (base, m2))
    assert 1.0 < n2 / n0 < 1.06
    m2.eval()
    y = m2(torch.zeros(1, 3, 640, 640))
    y = y[0] if isinstance(y, (tuple, list)) else y
    assert y.shape[-1] == 160 * 160 + 80 * 80 + 40 * 40 + 20 * 20


def test_gaussian_targets_are_distributions_centred_on_the_edge():
    t = torch.tensor([[3.3, 7.0, 0.2, 14.5]])
    q = gaussian_edge_targets(t, torch.full_like(t, 0.8), 16)
    assert torch.allclose(q.sum(-1), torch.ones(1, 4), atol=1e-5)
    mean = (q * torch.arange(16.0)).sum(-1)
    assert torch.allclose(mean[0, :2], t[0, :2], atol=0.02)  # away from the borders the mean is the edge
    narrow = gaussian_edge_targets(t, torch.full_like(t, 0.3), 16)
    assert narrow[0, 1].max() > q[0, 1].max()  # smaller sigma -> sharper target


def _toy_inputs(pred_bins):
    A, reg = 3, 16
    anchor_points = torch.tensor([[5.5, 5.5], [6.5, 5.5], [20.5, 20.5]])
    target_bboxes = torch.zeros(1, A, 4)
    target_bboxes[0, 0] = torch.tensor([2.0, 3.0, 9.0, 8.0])
    target_bboxes[0, 1] = torch.tensor([2.0, 3.0, 9.0, 8.0])
    fg = torch.tensor([[True, True, False]])
    scores = torch.zeros(1, A, 10)
    scores[0, :2, 1] = 1.0
    pred_dist = pred_bins.view(1, A, 4 * reg).clone().requires_grad_(True)
    pred_bboxes = target_bboxes.clone()
    return pred_dist, pred_bboxes, anchor_points, target_bboxes, scores, scores.sum(), fg


def test_noise_aware_loss_prefers_the_target_distribution_and_has_gradients():
    loss = NoiseAwareBboxLoss(16, rel=0.05, min_sigma=0.5)
    stride = torch.ones(3, 1)
    imgsz = torch.tensor([640.0, 640.0])
    # prediction = log of the Gaussian target itself vs a flat prediction
    ap = torch.tensor([[5.5, 5.5], [6.5, 5.5], [20.5, 20.5]])
    tb = torch.tensor([[2.0, 3.0, 9.0, 8.0]] * 2 + [[0, 0, 1, 1.0]])
    from ultralytics.utils.tal import bbox2dist
    ltrb = bbox2dist(ap, tb)
    wh = tb[:, 2:] - tb[:, :2]
    side = torch.cat([wh[:, :1], wh[:, 1:], wh[:, :1], wh[:, 1:]], -1)
    good = (gaussian_edge_targets(ltrb, (0.05 * side).clamp(min=0.5), 16) + 1e-6).log()  # finite logits
    flat = torch.zeros(3, 4, 16)
    out = {}
    for name, bins in (("good", good), ("flat", flat)):
        pd, pb, a, t, s, ss, fg = _toy_inputs(bins)
        li, ld = loss(pd, pb, a, t, s, ss, fg, imgsz, stride)
        ld.backward()
        assert torch.isfinite(pd.grad).all()
        out[name] = ld.item()
    assert out["good"] < out["flat"]


def test_noise_aware_loss_on_empty_foreground_is_zero():
    loss = NoiseAwareBboxLoss(16)
    pd, pb, a, t, s, ss, fg = _toy_inputs(torch.zeros(3, 4, 16))
    fg[:] = False
    li, ld = loss(pd, pb, a, t, s, torch.tensor(1.0), fg, torch.tensor([640.0, 640.0]), torch.ones(3, 1))
    assert ld.item() == 0.0 and ld.requires_grad


def test_m3_full_model_loss_runs():
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    m.args = get_cfg()
    m = apply_noise_box(m, {"rel": 0.05, "min_sigma": 0.5})
    m.train()
    batch = {"img": torch.rand(2, 3, 320, 320), "batch_idx": torch.tensor([0.0, 1.0]),
             "cls": torch.tensor([[1.0], [3.0]]), "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.3], [0.4, 0.6, 0.1, 0.1]])}
    total, items = m.loss(batch)
    assert torch.isfinite(total).all() and len(items) == 3
    total.sum().backward()


def test_m2_m3_configs_change_one_thing_each():
    b = yaml.safe_load((REPO / "configs/B2_yolo11n_scratch.yaml").read_text())
    for name, key in (("FP_M2_yolo11n_scratch", "model"), ("FP_M3_yolo11n_scratch", "noise_box")):
        c = yaml.safe_load((REPO / f"configs/{name}.yaml").read_text())
        assert c["train"] == b["train"]
        top = {k for k in set(b) | set(c) if b.get(k) != c.get(k)} - {"id"}
        assert top == {key}
