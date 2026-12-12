"""Tuning folds (official training images only), image-size configs, corruption scaling, AP by fracture size."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ecr_frac.consistency import corrupt_gpu, feather, make_corrupted_view
from mf_yolo.cv import read_folds, source_of, write_fold_yaml
from mf_yolo.tune_eval import ap_for_bin, size_ap

REPO = Path(__file__).resolve().parents[1]


def _fake_root(tmp_path):
    for sp, n, _, _ in read_folds():
        d = tmp_path / "data" / sp / "images"
        d.mkdir(parents=True, exist_ok=True)
        (d / n).touch()
    return tmp_path / "data"


def test_tuning_fold_uses_only_training_images_and_keeps_sources_together(tmp_path):
    root = _fake_root(tmp_path)
    for k in (0, 1):
        y = yaml.safe_load(write_fold_yaml(root, k, tmp_path / f"o{k}", tune=True).read_text())
        tr, va = (Path(y[s]).read_text().split() for s in ("train", "val"))
        assert len(tr) + len(va) == 1347 and not set(tr) & set(va)
        assert all("/train/images/" in p for p in tr + va)
        assert not {source_of(Path(p).name) for p in tr} & {source_of(Path(p).name) for p in va}
    y = yaml.safe_load(write_fold_yaml(root, 0, tmp_path / "cv").read_text())  # cross-validation folds unchanged
    assert sum(len(Path(y[s]).read_text().split()) for s in ("train", "val")) == 1539


@pytest.mark.parametrize("base", ["B2_yolo11n_flat", "ECR_M_ecr_frac"])
@pytest.mark.parametrize("size", [800, 960])
def test_image_size_configs_differ_only_in_imgsz(base, size):
    b = yaml.safe_load((REPO / "configs" / f"{base}.yaml").read_text(encoding="utf-8"))
    m = yaml.safe_load((REPO / "configs" / f"{base}_img{size}.yaml").read_text(encoding="utf-8"))
    assert m["id"] == f"{base}_img{size}" and m["train"]["imgsz"] == size
    b["id"], b["train"]["imgsz"] = m["id"], size
    assert m == b


@pytest.mark.parametrize("fam,lvl", [("blur", 3.0), ("contrast", 0.5), ("lowres", 4.0)])
@pytest.mark.parametrize("s", [1.25, 1.5])
def test_corruption_has_the_same_physical_strength_at_larger_sizes(fam, lvl, s):
    g = torch.Generator().manual_seed(0)
    small = torch.nn.functional.interpolate(torch.rand(1, 3, 40, 40, generator=g), size=(320, 320), mode="bicubic").clamp(0, 1)
    up = lambda x: torch.nn.functional.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
    want = up(corrupt_gpu(small[0], fam, lvl)[None])
    err = lambda scale: float((corrupt_gpu(up(small)[0], fam, lvl, scale)[None] - want).abs().mean())
    assert err(s) < 0.01
    if fam != "contrast":
        assert err(s) < 0.5 * err(1.0)


def test_noise_is_drawn_at_640_and_enlarged():
    torch.manual_seed(0)
    n = corrupt_gpu(torch.full((3, 480, 480), 0.5), "noise", 0.06, 1.5) - 0.5
    assert n.shape == (3, 480, 480) and torch.equal(n[0], n[2])
    corr = float((n[0, :, 1:] * n[0, :, :-1]).mean() / n[0].var())
    assert corr > 0.4  # neighbouring pixels share noise, as in an enlarged noisy image


def test_scale_one_is_the_original_behaviour():
    img = torch.rand(2, 3, 64, 64)
    batch = {"img": img, "batch_idx": torch.tensor([0., 1.]), "cls": torch.tensor([[1.], [8.]]),
             "bboxes": torch.tensor([[.5, .5, .3, .3], [.4, .4, .2, .2]])}
    import random
    outs = []
    for kw in ({}, {"scale": 1.0}):
        random.seed(3); torch.manual_seed(3)
        outs.append(make_corrupted_view(batch, ["region", "context", "whole"], **kw)[0])
    assert torch.equal(*outs)
    m = torch.zeros(1, 64, 64); m[:, 20:40, 20:40] = 1
    assert feather(m, 1.25).shape == feather(m, 1.5).shape == m.shape


def test_ap_by_size():
    gt = np.array([[0, 0, 50, 50], [100, 100, 300, 300]], float)
    perfect = [(gt, np.array([.9, .8]), gt)]
    for lo, hi, n in ((0, 1e9, 2), (0, 96, 1), (96, 1e9, 1)):
        r = ap_for_bin(perfect, lo, hi)
        assert r["n_gt"] == n and r["AP50"] == pytest.approx(1.0) and r["AP50_95"] == pytest.approx(1.0)
    only_large = [(gt[1:], np.array([.9]), gt)]
    assert ap_for_bin(only_large, 0, 96)["AP50"] == 0.0  # the large detection is ignored, the small box is missed
    assert ap_for_bin(only_large, 96, 1e9)["AP50"] == pytest.approx(1.0)
    fp = [(np.vstack([[400, 400, 440, 440], gt]), np.array([.95, .9, .8]), gt)]
    assert ap_for_bin(fp, 0, 96)["AP50"] == pytest.approx(0.5)  # a small false alarm ranked first
    assert ap_for_bin(fp, 96, 1e9)["AP50"] == pytest.approx(1.0)  # and it does not hurt the large group


def test_size_ap_ignores_healthy():
    rows = [{"cls": np.array([2, 8]), "conf": np.array([.99, .9]), "box": np.array([[0, 0, 600, 600], [10, 10, 60, 60]], np.float32),
             "gt_cls": np.array([5]), "gt_box": np.array([[10, 10, 60, 60]], np.float32)}]
    r = size_ap(rows)
    assert r["all"]["AP50"] == pytest.approx(1.0) and r["large"]["n_gt"] == 0


def _table_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("imgsz_table", REPO / "scripts" / "imgsz_table.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_image_size_table(tmp_path):
    import json
    t = _table_module()
    gain = {640: 0.0, 800: 0.004, 960: 0.02}
    for name, base in t.MODELS:
        for s in t.SIZES:
            for f in t.FOLDS:
                d = tmp_path / "r" / t.run_id(base, s, f)
                d.mkdir(parents=True)
                ap = {"AP50": .8}
                (d / "val_metrics.json").write_text(json.dumps(dict(
                    mAP50=.9, mAP50_95=.5 + (gain[s] if name == "ECR-Frac" else 0), fracture_macro_mAP50_95=.45, split="val",
                    tune_fold=f, batch_used=16, batch_requested=16, parameters=2.6e6, gflops=6.5, peak_gpu_gb=5.0,
                    train_seconds=3600, speed_ms={"inference": 3.0}, fracture_size_ap={"small_medium": ap, "large": ap})))
    runs, missing = t.collect(tmp_path / "r")
    rows = t.table(runs)
    assert not missing and len(rows) == 6
    v = t.verdict(rows)
    assert v["YOLO11n"][0] == 640 and v["ECR-Frac"][0] == 960
    t.write(rows, runs, tmp_path / "o")
    assert "\\bottomrule" in (tmp_path / "o" / "table.tex").read_text() and len((tmp_path / "o" / "runs.csv").read_text().split()) > 12
    p = tmp_path / "r" / t.run_id("ECR_M_ecr_frac", 960, 1) / "val_metrics.json"
    p.write_text(p.read_text().replace('"batch_used": 16', '"batch_used": 8'))
    with pytest.raises(SystemExit):
        t.collect(tmp_path / "r")


def test_early_backward_gives_the_same_loss_and_gradients():
    import random
    from types import SimpleNamespace
    from ultralytics.nn.tasks import DetectionModel
    from ecr_frac.consistency import ECRDetectionModel
    torch.manual_seed(0)
    m = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    m.__class__, m.criterion = ECRDetectionModel, None
    m.ecr = dict(modes=["region", "context", "whole"], weighting="evidence", gamma=1.0, lambda_loc=1.0, lambda_sub=.25)
    m.train()
    b = {"img": torch.rand(2, 3, 320, 320), "batch_idx": torch.tensor([0., 0., 1.]),
         "cls": torch.tensor([[8.], [2.], [6.]]),
         "bboxes": torch.tensor([[.3, .3, .2, .2], [.5, .5, .8, .8], [.6, .6, .25, .2]])}
    state = {k: v.clone() for k, v in m.state_dict().items()}
    res = []
    for early in (None, lambda l: l.backward()):
        m.load_state_dict(state); m.zero_grad(); m.early_backward = early
        random.seed(5); torch.manual_seed(5)
        loss, items = m.loss(b)
        loss.backward()
        assert m.last_ecr["loc"] > 0
        res.append((float(loss.detach()), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]),
                    {k: float(v) for k, v in items.items()}))
    assert res[0][0] == pytest.approx(res[1][0], rel=1e-5) and res[0][2] == pytest.approx(res[1][2], rel=1e-5)
    g0, g1 = res[0][1], res[1][1]
    assert g0.norm() > 0 and float((g0 - g1).norm() / g0.norm()) < 1e-4  # equal up to float32 rounding


def test_early_backward_hook_is_not_saved_with_the_model():
    import copy, pickle
    from ecr_frac.consistency import _EarlyBackward
    h = _EarlyBackward(trainer=object())
    assert copy.deepcopy(h).trainer is None and pickle.loads(pickle.dumps(h)).trainer is None
