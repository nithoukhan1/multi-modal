"""ECR-B04: training-only degradation predictor (after Gu & Chen 2026, PDAD's degradation-proxy branch).

Training images get the same random corruption as ECR-B01 (p = 0.5). A small head on the neck features
(GAP of P3/P4/P5 -> MLP) predicts which corruption was applied (blur / noise / contrast / lowres / none) and its
normalised strength. Loss = detection loss + alpha * (CE(type) + MSE(strength)). The head is ignored at inference,
so the deployed detector is a plain YOLO11n. (We do not use PDAD's GAN restoration branch.)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK

from .corruptions import SEEN, corrupt

FAMS = list(SEEN)          # 0..3
NONE_ID = len(FAMS)        # 4 = no corruption


def _norm_strength(fam: str, level: float) -> float:
    lo, hi = SEEN[fam][0], SEEN[fam][-1]
    s = (level - lo) / (hi - lo)  # contrast: lower keep-fraction = stronger; lo=0.7, hi=0.3 -> still 0..1
    return float(np.clip(s, 0.0, 1.0))


class LabelledCorruptAug:
    """Like CorruptAug, but records labels['deg'] = [type_id, strength in 0..1] for the degradation head."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, labels: dict) -> dict:
        if np.random.random() >= self.p:
            labels["deg"] = torch.tensor([float(NONE_ID), 0.0])
            return labels
        fam = FAMS[np.random.randint(len(FAMS))]
        lo, hi = SEEN[fam][0], SEEN[fam][-1]
        lvl = float(np.random.uniform(min(lo, hi), max(lo, hi)))
        img = labels["img"].astype(np.float32) / 255.0
        out = corrupt(img, fam, lvl, np.random.default_rng(np.random.randint(2 ** 31)))
        labels["img"] = (out * 255.0).round().clip(0, 255).astype(np.uint8)
        labels["deg"] = torch.tensor([float(FAMS.index(fam)), _norm_strength(fam, lvl)])
        return labels


class DegLabelDataset(YOLODataset):
    corrupt_p: float = 0.5

    def build_transforms(self, hyp=None):
        t = super().build_transforms(hyp)
        if self.augment:
            t.insert(len(t.transforms) - 1, LabelledCorruptAug(p=self.corrupt_p))
        return t

    @staticmethod
    def collate_fn(batch):
        deg = [b.pop("deg", torch.tensor([float(NONE_ID), 0.0])) for b in batch]
        out = YOLODataset.collate_fn(batch)
        out["deg"] = torch.stack(deg, 0)
        return out


class DegHead(nn.Module):
    def __init__(self, chs, hidden: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(sum(chs), hidden), nn.SiLU(), nn.Linear(hidden, NONE_ID + 2))

    def forward(self, feats):
        z = torch.cat([f.float().mean((2, 3)) for f in feats], 1)
        out = self.mlp(z)
        return out[:, : NONE_ID + 1], out[:, NONE_ID + 1]  # type logits (5), strength (1)


class DegDetectionModel(DetectionModel):
    deg_alpha: float = 0.5

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        train_aux = preds is None and self.training and "deg" in batch
        if preds is None:
            preds = self.forward(batch["img"])
        loss, items = self.criterion(preds, batch)
        if not train_aux:
            return loss, items
        p = self.criterion.parse_output(preds)
        logits, strength = self.deg_head(p["feats"])
        y = batch["deg"].to(logits.device)
        t = y[:, 0].long()
        l_type = F.cross_entropy(logits, t)
        m = t != NONE_ID
        l_str = F.mse_loss(torch.sigmoid(strength[m]), y[m, 1]) if bool(m.any()) else logits.sum() * 0.0
        aux = self.deg_alpha * (l_type + l_str)
        bs = batch["img"].shape[0]
        self.last_deg = {"type": float(l_type.detach()), "strength": float(l_str.detach())}
        return loss.sum() + aux * bs, items


def make_deg_trainer(p: float, alpha: float):
    class DegTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode=mode, batch=batch)
            if mode == "train" and isinstance(ds, YOLODataset):
                ds.__class__ = DegLabelDataset
                ds.corrupt_p = p
                ds.transforms = ds.build_transforms(self.args)
            return ds

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = self.set_model_names_for_load(
                DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
            if weights:
                model.load(weights)
            det = model.model[-1]
            chs = [seq[0].conv.in_channels for seq in det.cv2]
            model.__class__ = DegDetectionModel
            model.deg_head = DegHead(chs)
            model.deg_alpha = alpha
            model.criterion = None
            return model

    return DegTrainer
