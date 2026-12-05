"""Partial transfer of pretrained weights (FracPrior-YOLO M1b, fracture-prior pretraining with a fresh box branch).

Ultralytics copies every pretrained tensor whose name and shape match. `make_partial_transfer_trainer` wraps a trainer
so that, after that copy, the parameters whose names start with one of `reinit` prefixes are reset to the standard
YOLO initialisation (taken from a freshly built model, including the Detect bias initialisation).

Used for M1b: the GRAZPEDWRI-DX pretraining teaches *what a fracture looks like*, but its radiologists draw tighter
boxes than HBFMID's annotators (pretrained boxes ~0.54x the HBFMID box area, experiments/S15). The box branch of the
Detect head (model.23.cv2) is therefore re-initialised and learns HBFMID's box style from scratch.
"""
from __future__ import annotations

import torch


def reinit_params(model: torch.nn.Module, fresh: torch.nn.Module, prefixes) -> list[str]:
    """Copy every tensor whose name starts with one of `prefixes` from `fresh` into `model`. Returns the names."""
    prefixes = tuple(prefixes)
    sd, done = model.state_dict(), []
    with torch.no_grad():
        for k, v in fresh.state_dict().items():
            if k.startswith(prefixes):
                sd[k].copy_(v)
                done.append(k)
    if not done:
        raise ValueError(f"no parameter matches {prefixes}")
    return done


def make_partial_transfer_trainer(base, reinit):
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import LOGGER

    class PartialTransferTrainer(base):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if weights:
                fresh = DetectionModel(cfg or model.yaml, nc=self.data["nc"], ch=self.data["channels"], verbose=False)
                names = reinit_params(model, fresh, reinit)
                LOGGER.info(f"Partial transfer: re-initialised {len(names)} tensors under {list(reinit)}")
            return model

    return PartialTransferTrainer
