"""Per-class error types on HBFMID validation for one trained model.

For each ground-truth box, the best prediction (conf >= operating threshold) decides its outcome:
  correct      same class, IoU >= 0.5
  loose_box    same class, 0.1 <= IoU < 0.5          (found, box drawn badly)
  wrong_class  other fracture class, IoU >= 0.5       (found, mislabelled)
  missed       nothing with IoU >= 0.1
Also: IoU of correct detections, box size, X-ray vs MRI, and false positives per image.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from mf_yolo import CLASS_NAMES
from mf_yolo.evaluate import hbfmid_items, iou_matrix, run

w, thr = sys.argv[1], float(sys.argv[2])
rows = run(w, hbfmid_items("valid", "../Bone Fractures Detection"))
out = defaultdict(lambda: defaultdict(int))
ious = defaultdict(list)
fp = 0
for r in rows:
    k = r["conf"] >= thr
    pc, pb = r["cls"][k], r["box"][k]
    mri = "mri" in r["file"].lower()
    used = np.zeros(len(pc), bool)
    for c, b in zip(r["gt_cls"], r["gt_box"]):
        name = CLASS_NAMES[c]
        side = np.sqrt((b[2] - b[0]) * (b[3] - b[1]))
        tag = "small" if side < 64 else "large"
        iou = iou_matrix(b[None], pb)[0] if len(pb) else np.zeros(0)
        same = iou * (pc == c)
        if len(iou) and same.max() >= 0.5:
            o = "correct"; ious[name].append(float(same.max())); used[same.argmax()] = True
        elif len(iou) and same.max() >= 0.1:
            o = "loose_box"; used[same.argmax()] = True
        elif len(iou) and iou.max() >= 0.5:
            o = "wrong_class:" + CLASS_NAMES[pc[iou.argmax()]]
        else:
            o = "missed"
        for key in (name, "ALL", "ALL_" + tag, "ALL_" + ("MRI" if mri else "Xray")):
            out[key][o.split(":")[0]] += 1
            out[key]["n"] += 1
        if o.startswith("wrong"):
            out["confusions"][f"{name} -> {o.split(':')[1]}"] += 1
    fp += int((~used).sum())
res = {k: dict(v) for k, v in out.items()}
res["median_iou_correct"] = {k: float(np.median(v)) for k, v in ious.items()}
res["unmatched_predictions_per_image"] = fp / len(rows)
print(json.dumps(res, indent=1))
