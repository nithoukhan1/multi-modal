"""The one-time test evaluation must stop before reading the test split unless every frozen checkpoint is verified."""
import json
import sys

import pytest

from mf_yolo import final_test as ft


def test_frozen_list():
    f = json.loads(ft.FROZEN.read_text())
    assert len(f) == len({e["run"] for e in f}) == 51
    assert sum(e["run"].startswith("ECR_FP_ecr_frac_fprior") for e in f) == 5


def test_reproduces_tolerance():
    e = {"val_mAP50": 0.9, "val_mAP50_95": 0.5}
    assert ft.reproduces(e, 0.9005, 0.4995) and not ft.reproduces(e, 0.9, 0.503) and not ft.reproduces(e, 0.89, 0.5)


def test_subset_refused_on_test_split(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["x", "--search", str(tmp_path), "--out", str(tmp_path / "o"), "--only", "a"])
    with pytest.raises(SystemExit, match="not allowed"):
        ft.main()


def test_stops_when_checkpoint_missing_or_wrong(monkeypatch, tmp_path):
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "B1_yolov8n_flat_s0_best.pt").write_bytes(b"x")
    splits = []

    def fake_val(p, data, split, out, device):
        splits.append(split)
        return {"mAP50": 0.1, "mAP50_95": 0.1}
    monkeypatch.setattr(ft, "ultra_val", fake_val)
    monkeypatch.setattr(ft, "find_hbfmid", lambda r: tmp_path)
    monkeypatch.setattr(ft, "write_data_yaml", lambda r, o: o)
    monkeypatch.setattr(sys, "argv", ["x", "--search", str(tmp_path / "w"), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="STOPPED before the test split"):
        ft.main()
    assert splits == ["val"]
    assert len(json.loads((tmp_path / "o" / "checkpoints.json").read_text())["problems"]) == 51
