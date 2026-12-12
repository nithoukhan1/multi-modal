"""Baseline configs of the comparison table use YOLO11n's training settings (notes/29)."""
from pathlib import Path

import pytest
import yaml

C = Path(__file__).resolve().parents[1] / "configs"


def _load(n):
    return yaml.safe_load((C / f"{n}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name,weights,allowed", [
    ("B1_yolov8n_flat", "yolov8n.pt", set()),
    ("B4_yolov10n_flat", "yolov10n.pt", set()),
    ("B5_yolo12n_flat", "yolo12n.pt", set()),
    ("B6_rtdetr_l", "rtdetr-l.pt", {"optimizer", "lr0", "momentum", "weight_decay"})])
def test_baseline_differs_only_in_model(name, weights, allowed):
    b, m = _load("B2_yolo11n_flat"), _load(name)
    assert m["id"] == name and m["model"] == weights and m["method"] == b["method"] and set(m) == set(b)
    assert {k for k in set(b["train"]) | set(m["train"]) if b["train"].get(k) != m["train"].get(k)} == allowed
