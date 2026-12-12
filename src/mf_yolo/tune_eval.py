"""Extra evaluation for tuning runs: fracture AP by fracture size, on the held-out tuning images.

Class-agnostic ("is there a fracture here"), Healthy ignored. Size = sqrt(box area) in the 640 x 640 source image, so
the groups contain the same boxes whatever the training image size:
    small_medium : side < 96 px      large : side >= 96 px      (96 px = COCO's medium/large limit)
As in COCO, boxes of the other size group are ignored: a detection matched to one of them, or an unmatched detection
whose own size is in the other group, counts neither for nor against the model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import FRACTURE_IDS
from .evaluate import IOUV, iou_matrix, remap_nms

BINS = {"all": (0.0, 1e9), "small_medium": (0.0, 96.0), "large": (96.0, 1e9)}
REC = np.linspace(0, 1, 101)


def _side(b):
    return np.sqrt(np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None))


def ap_for_bin(images, lo: float, hi: float) -> dict:
    """images: list of (pred_boxes, pred_conf, gt_boxes). COCO-style greedy matching, 101-point AP."""
    conf, status, n_gt = [], [], 0  # status per detection and IoU threshold: 1 TP, 0 FP, -1 ignored
    for pb, pc, gb in images:
        o = np.argsort(-pc, kind="stable")
        pb, pc = pb[o], pc[o]
        gi = ~((_side(gb) >= lo) & (_side(gb) < hi)) if len(gb) else np.zeros(0, bool)
        n_gt += int((~gi).sum())
        out_range = ~((_side(pb) >= lo) & (_side(pb) < hi)) if len(pb) else np.zeros(0, bool)
        iou = iou_matrix(pb, gb)
        st = np.zeros((len(pb), len(IOUV)), int)
        for t, thr in enumerate(IOUV):
            free = np.ones(len(gb), bool)
            for d in range(len(pb)):
                best = -1
                for ign in (False, True):  # a box of this size group is preferred over an ignored one
                    c = np.flatnonzero(free & (gi == ign) & (iou[d] >= thr)) if len(gb) else []
                    if len(c):
                        best = c[iou[d][c].argmax()]
                        break
                if best >= 0:
                    free[best] = False
                    st[d, t] = -1 if gi[best] else 1
                elif out_range[d]:
                    st[d, t] = -1
        conf.append(pc)
        status.append(st)
    if n_gt == 0:
        return {"AP50": None, "AP50_95": None, "n_gt": 0}
    conf, status = np.concatenate(conf), np.concatenate(status)
    status = status[np.argsort(-conf, kind="stable")]
    aps = []
    for t in range(len(IOUV)):
        s = status[status[:, t] >= 0, t]
        if len(s) == 0:
            aps.append(0.0)
            continue
        tp, fp = np.cumsum(s == 1), np.cumsum(s == 0)
        r, p = tp / n_gt, tp / (tp + fp)
        p = np.maximum.accumulate(p[::-1])[::-1]
        i = np.searchsorted(r, REC, side="left")
        aps.append(float(np.where(i < len(p), p[np.minimum(i, len(p) - 1)], 0.0).mean()))
    return {"AP50": aps[0], "AP50_95": float(np.mean(aps)), "n_gt": n_gt}


def size_ap(rows) -> dict:
    """rows: output of mf_yolo.evaluate.run on 640 x 640 source images."""
    m = {i: 0 for i in FRACTURE_IDS}
    images = []
    for r in rows:
        _, pb, pc = remap_nms(r["cls"], r["box"], r["conf"], m)
        images.append((pb, pc, r["gt_box"][np.isin(r["gt_cls"], list(m))]))
    return {k: ap_for_bin(images, *v) for k, v in BINS.items()}


def tune_items(list_file):
    for ln in Path(list_file).read_text().splitlines():
        p = Path(ln)
        yield p, p.parent.parent / "labels" / (p.stem + ".txt"), None
