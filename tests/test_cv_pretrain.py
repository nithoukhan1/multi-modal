"""Grouped 5-fold cross-validation file, fracture-prior pretraining data and weight lookup (no dataset needed)."""
import importlib.util
from collections import defaultdict
from pathlib import Path

import pytest

from mf_yolo.cv import FOLD_FILE, K, read_folds, source_of
from mf_yolo.data import find_weights, write_grazpedwri_yaml

REPO = Path(__file__).resolve().parents[1]


def test_source_of():
    assert source_of("abc_jpg.rf.123456.jpg") == "abc_jpg"
    assert source_of("plain.jpg") == "plain.jpg"


def test_fold_file_covers_every_image_once_and_keeps_sources_together():
    rows = read_folds(FOLD_FILE)
    assert len(rows) == 1539
    assert len({(sp, n) for sp, n, _, _ in rows}) == 1539
    assert {sp for sp, *_ in rows} == {"train", "valid", "test"}
    folds_of = defaultdict(set)
    for _, n, g, f in rows:
        assert g == source_of(n)
        folds_of[g].add(f)
    assert all(len(v) == 1 for v in folds_of.values())  # no source image in two folds
    sizes = [sum(f == k for *_, f in rows) for k in range(K)]
    assert min(sizes) > 0.8 * 1539 / K and max(sizes) < 1.2 * 1539 / K


def test_find_weights(tmp_path):
    assert find_weights("yolo11n.pt") == "yolo11n.pt"
    assert find_weights(False) is False
    (tmp_path / "nb" / "weights").mkdir(parents=True)
    w = tmp_path / "nb" / "weights" / "PRE_x_s0_best.pt"
    w.write_bytes(b"0")
    assert Path(find_weights("find:PRE_x_s0", search=(str(tmp_path),))) == w
    with pytest.raises(FileNotFoundError):
        find_weights("find:missing_s0", search=(str(tmp_path),))


def test_grazpedwri_yaml(tmp_path):
    y = write_grazpedwri_yaml(tmp_path, tmp_path / "d.yaml").read_text()
    assert "nc: 1" in y and "'fracture'" in y and "images/train" in y and "images/val" in y


def _prep():
    spec = importlib.util.spec_from_file_location("prep", REPO / "scripts" / "prepare_grazpedwri.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_grazpedwri_patient_split_and_fracture_only_labels(tmp_path):
    m = _prep()
    assert m.split_of("1234") == m.split_of("1234")  # deterministic, by patient
    vals = sum(m.split_of(str(i)) == "val" for i in range(4000))
    assert 120 < vals < 280  # about 5 %
    src = tmp_path / "a.txt"
    src.write_text("3 0.5 0.5 0.1 0.1\n8 0.2 0.2 0.1 0.1\n3 0.3 0.3 0.2 0.2\n")
    assert m.write_label(str(src), str(tmp_path / "b.txt")) == 2
    assert (tmp_path / "b.txt").read_text().split("\n")[:2] == ["0 0.5 0.5 0.1 0.1", "0 0.3 0.3 0.2 0.2"]
    assert m.write_label(str(tmp_path / "none.txt"), str(tmp_path / "c.txt")) == 0  # image without labels: negative
    assert (tmp_path / "c.txt").read_text() == ""


def test_configs_m1_differs_from_baseline_only_in_start_weights():
    import yaml
    b = yaml.safe_load((REPO / "configs" / "B2_yolo11n_scratch.yaml").read_text())
    m = yaml.safe_load((REPO / "configs" / "FP_M1_yolo11n_scratch.yaml").read_text())
    assert m["model"] == b["model"] and m["method"] == b["method"]
    diff = {k for k in set(b["train"]) | set(m["train"]) if b["train"].get(k) != m["train"].get(k)}
    assert diff == {"pretrained"}
    assert m["train"]["pretrained"] == "find:PRE_grazpedwri_fracture_yolo11n_s0"


def test_partial_transfer_resets_only_the_box_branch():
    import torch
    from ultralytics.nn.tasks import DetectionModel
    from mf_yolo.transfer import reinit_params
    torch.manual_seed(0)
    src = DetectionModel("yolo11n.yaml", nc=1, verbose=False)
    for p in src.parameters():
        p.data.add_(1.0)  # make "pretrained" values distinguishable
    torch.manual_seed(1)
    model = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    model.load(src, verbose=False)
    torch.manual_seed(2)
    fresh = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    names = reinit_params(model, fresh, ["model.23.cv2"])
    sd, fsd, ssd = model.state_dict(), fresh.state_dict(), src.state_dict()
    assert names and all(k.startswith("model.23.cv2") for k in names)
    assert all(torch.equal(sd[k], fsd[k]) for k in names)
    assert torch.equal(sd["model.0.conv.weight"], ssd["model.0.conv.weight"])  # backbone still pretrained
    assert torch.equal(sd["model.23.cv3.0.0.0.conv.weight"], ssd["model.23.cv3.0.0.0.conv.weight"])  # class branch too


def test_box_style_harmonisation(tmp_path):
    from mf_yolo.data import scale_yolo_line
    assert scale_yolo_line("0 0.5 0.5 0.2 0.1", 1.5, 2.0) == "0 0.500000 0.500000 0.300000 0.200000"
    c, x, y, w, h = scale_yolo_line("0 0.05 0.5 0.2 0.1", 2.0, 1.0).split()  # clipped at the left edge
    assert float(x) - float(w) / 2 >= 0 and abs(float(x) + float(w) / 2 - 0.25) < 1e-6
    for sp in ("train", "val"):
        (tmp_path / "src" / "images" / sp).mkdir(parents=True)
        (tmp_path / "src" / "labels" / sp).mkdir(parents=True)
        (tmp_path / "src" / "images" / sp / "a.jpg").write_bytes(b"x")
        (tmp_path / "src" / "labels" / sp / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    y = write_grazpedwri_yaml(tmp_path / "src", tmp_path / "run" / "d.yaml", box_scale=[1.5, 1.5])
    new = tmp_path / "run" / "grazpedwri_harmonised"
    assert str(new.as_posix()) in y.read_text()
    assert (new / "images" / "train").is_dir() and not (new / "images" / "train").is_symlink()
    assert (new / "images" / "train" / "a.jpg").read_bytes() == b"x"
    assert (new / "labels" / "train" / "a.txt").read_text().strip() == "0 0.500000 0.500000 0.300000 0.300000"
    assert (tmp_path / "src" / "labels" / "train" / "a.txt").read_text() == "0 0.5 0.5 0.2 0.2\n"  # source untouched
