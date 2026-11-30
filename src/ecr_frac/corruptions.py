"""Image corruptions for robustness training (ECR-B01 baseline) and the HBFMID corruption benchmark.

Training families ("seen"):   blur, noise, contrast, lowres
Held-out families ("unseen"): jpeg, motion, gamma   (used only for evaluation, never in training)
All functions take/return float32 RGB or BGR images in [0, 1] (channel order does not matter).
"""
from __future__ import annotations

import cv2
import numpy as np

SEEN = {  # mild, moderate, severe
    "blur": [1.5, 3.0, 6.0],
    "noise": [0.03, 0.06, 0.12],
    "contrast": [0.7, 0.5, 0.3],
    "lowres": [2, 4, 8],
}
UNSEEN = {
    "jpeg": [30, 15, 8],            # JPEG quality
    "motion": [7, 15, 25],          # horizontal motion-blur kernel length (px)
    "gamma": [1.6, 2.2, 3.0],       # darkening gamma
}
SEVERITIES = ["mild", "moderate", "severe"]


def corrupt(img: np.ndarray, family: str, level, rng: np.random.Generator) -> np.ndarray:
    if family == "blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(level))
    if family == "noise":
        g = rng.normal(0.0, level, img.shape[:2]).astype(np.float32)[..., None]
        return np.clip(img + g, 0, 1)
    if family == "contrast":
        m = img.mean()
        return np.clip(m + (img - m) * level, 0, 1)
    if family == "lowres":
        h, w = img.shape[:2]
        level = max(1, int(round(level)))
        small = cv2.resize(img, (max(1, w // level), max(1, h // level)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if family == "jpeg":
        u8 = (img * 255).round().clip(0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
    if family == "motion":
        k = np.zeros((int(level), int(level)), np.float32)
        k[int(level) // 2, :] = 1.0 / int(level)
        return cv2.filter2D(img, -1, k)
    if family == "gamma":
        return np.clip(img, 0, 1) ** float(level)
    raise ValueError(family)


class CorruptAug:
    """Ultralytics-compatible training transform: with probability p, apply one random seen corruption
    with a random strength between mild and severe. Operates on labels['img'] (uint8 BGR), boxes unchanged."""

    def __init__(self, p: float = 0.5):
        self.p = p  # uses numpy's global RNG, which Ultralytics seeds per dataloader worker

    @staticmethod
    def sample():
        fam = list(SEEN)[np.random.randint(len(SEEN))]
        lo, hi = SEEN[fam][0], SEEN[fam][-1]
        return fam, float(np.random.uniform(min(lo, hi), max(lo, hi)))

    def __call__(self, labels: dict) -> dict:
        if np.random.random() >= self.p:
            return labels
        img = labels["img"]
        fam, lvl = self.sample()
        out = corrupt(img.astype(np.float32) / 255.0, fam, lvl, np.random.default_rng(np.random.randint(2**31)))
        labels["img"] = (out * 255.0).round().clip(0, 255).astype(np.uint8)
        return labels
