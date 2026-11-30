"""Trainer mix-in that adds CorruptAug to the training pipeline (ECR-B01: corruption-augmentation baseline)."""
from __future__ import annotations

from ultralytics.data.dataset import YOLODataset

from .corruptions import CorruptAug


class CorruptAugDataset(YOLODataset):
    """YOLODataset whose training transforms include CorruptAug just before the final formatting step.
    Defined at module level so it can be pickled into dataloader workers."""

    corrupt_p: float = 0.5

    def build_transforms(self, hyp=None):
        t = super().build_transforms(hyp)
        if self.augment:
            t.insert(len(t.transforms) - 1, CorruptAug(p=self.corrupt_p))
        return t


def make_robust_trainer(base_cls, p: float):
    """Return a subclass of `base_cls` (a DetectionTrainer) that trains with corruption augmentation."""

    class RobustTrainer(base_cls):
        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode=mode, batch=batch)
            if mode == "train" and isinstance(ds, YOLODataset):
                ds.__class__ = CorruptAugDataset
                ds.corrupt_p = p
                ds.transforms = ds.build_transforms(self.args)
            return ds

    RobustTrainer.__name__ = f"Robust{base_cls.__name__}"
    return RobustTrainer
