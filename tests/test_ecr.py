"""Unit tests for ECR-Frac corruption code (run with src/ on PYTHONPATH)."""
import numpy as np
import pytest

from ecr_frac.corruptions import SEEN, UNSEEN, CorruptAug, corrupt


@pytest.mark.parametrize("fam", list(SEEN) + list(UNSEEN))
def test_corruptions_keep_shape_and_range(fam):
    rng = np.random.default_rng(0)
    img = rng.random((64, 80, 3)).astype(np.float32)
    for lvl in {**SEEN, **UNSEEN}[fam]:
        out = corrupt(img, fam, lvl, rng)
        assert out.shape == img.shape
        assert np.isfinite(out).all() and out.min() >= -1e-6 and out.max() <= 1 + 1e-6
        assert not np.allclose(out, img), f"{fam} at {lvl} did not change the image"


def test_corrupt_aug_probability_and_boxes_unchanged():
    np.random.seed(0)
    aug = CorruptAug(p=0.5)
    img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    changed = 0
    for _ in range(200):
        lab = {"img": img.copy(), "cls": np.array([[1.0]]), "instances": "boxes"}
        out = aug(lab)
        assert out["instances"] == "boxes" and out["img"].dtype == np.uint8 and out["img"].shape == img.shape
        changed += int(not np.array_equal(out["img"], img))
    assert 70 < changed < 130  # about half


def test_robust_dataset_inserts_transform_before_format():
    pytest.importorskip("ultralytics")
    from ultralytics.data.augment import Compose
    from ecr_frac.robust_train import CorruptAugDataset

    class Dummy(CorruptAugDataset):
        def __init__(self):  # bypass file loading; only test build_transforms wiring
            self.augment = True
            self.corrupt_p = 0.5

    import ultralytics.data.dataset as D
    orig = D.YOLODataset.build_transforms
    D.YOLODataset.build_transforms = lambda self, hyp=None: Compose([lambda x: x, "FORMAT"])
    try:
        t = Dummy().build_transforms(None)
    finally:
        D.YOLODataset.build_transforms = orig
    assert isinstance(t.transforms[-2], CorruptAug) and t.transforms[-1] == "FORMAT"
