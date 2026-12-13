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


def test_control_differs_from_b01_only_in_start_and_from_full_model_only_in_consistency():
    c, b01, full = _load("FP_B01_yolo11n_corruptaug_fprior"), _load("ECR_B01_yolo11n_corruptaug"), _load("ECR_FP_ecr_frac_fprior")
    assert c["corrupt_aug"] == b01["corrupt_aug"] and c["method"] == b01["method"]
    assert {k: v for k, v in c["train"].items() if k != "pretrained"} == b01["train"]
    assert c["train"] == full["train"] and c["model"] == full["model"]


def test_uniform_ablation_differs_from_full_model_only_in_conditioning():
    u, b03, full = _load("FP_B03_uniform_consistency_fprior"), _load("ECR_B03_uniform_consistency"), _load("ECR_FP_ecr_frac_fprior")
    assert u["train"] == full["train"] and u["model"] == full["model"] and u["method"] == full["method"]
    assert u["ecr"] == b03["ecr"] != full["ecr"]
