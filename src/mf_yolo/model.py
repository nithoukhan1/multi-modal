"""Build MF / control models from a standard Ultralytics detector (head surgery) and train them."""
from __future__ import annotations

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK

from .head import MFDetect
from .loss import MFDetectionLoss
from .taxonomy import build_taxonomy


class MFDetectionModel(DetectionModel):
    """DetectionModel whose criterion is MFDetectionLoss."""

    def init_criterion(self):
        return MFDetectionLoss(self)


def apply_head(model: DetectionModel, opts: dict) -> DetectionModel:
    """Replace the Detect head of a built (and weight-loaded) model according to opts.

    opts keys: mode (mf | flat_aux | flat_la | flat), taxonomy (variant name), tau, lambda_a,
               loss_kind (bce | cw | focal), focal_gamma, random_seed
    """
    mode = opts.get("mode", "mf")
    tax = build_taxonomy(opts.get("taxonomy", "clinical"), seed=opts.get("random_seed", 1234)) \
        if mode in ("mf", "flat_aux", "mf_dec") else None
    old = model.model[-1]
    new = MFDetect.from_detect(old, mode=mode, tax=tax, tau=opts.get("tau", 0.0),
                               lambda_a=opts.get("lambda_a", 0.0), loss_kind=opts.get("loss_kind", "bce"),
                               focal_gamma=opts.get("focal_gamma", 1.5))
    for k in ("f", "i", "type", "np"):
        if hasattr(old, k):
            setattr(new, k, getattr(old, k))
    model.model[-1] = new
    model.criterion = None
    model.__class__ = MFDetectionModel
    return model


class MFTrainer(DetectionTrainer):
    """Ultralytics DetectionTrainer that builds the MF / control model. Set MFTrainer.opts before training."""

    opts: dict = {}

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        )
        if weights:
            model.load(weights)
        return apply_head(model, self.opts)
