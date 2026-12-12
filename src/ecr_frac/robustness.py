"""HBFMID corruption-robustness benchmark on the validation split (or test split at the very end).

Clean + 4 seen families (blur, noise, contrast, lowres) + 3 held-out families (jpeg, motion, gamma), 3 strengths each,
applied to the whole image with a fixed seed (identical corrupted images for every model).
Reports mAP50, mAP50-95, fracture localisation recall and subtype accuracy, and the summaries:
  seen_mean_mAP50_95, unseen_mean_mAP50_95, relative robustness (= corrupted mean / clean).

Usage: python -m ecr_frac.robustness --weights best.pt --root "<Bone Fractures Detection>" --out robust_val.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mf_yolo.data import find_hbfmid
from .corruptions import SEEN, SEVERITIES, UNSEEN
from .diagnostics import build_masks, evaluate_condition, load_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--split", default="valid", choices=["valid"])  # test split only in the final frozen stage
    ap.add_argument("--device", default=None)
    ap.add_argument("--imgsz", type=int, default=640,
                    help="inference size (corruptions are always applied to the 640 x 640 source image first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ultralytics import YOLO
    t0 = time.time()
    items = load_items(find_hbfmid(a.root))
    build_masks(items)  # marks images with fractures (masks unused here)
    model = YOLO(a.weights)
    clean, agn = evaluate_condition(model, items, None, None, "whole", 0.25, a.device, imgsz=a.imgsz)
    thr = agn.get("f1_best_conf") or 0.25
    clean, _ = evaluate_condition(model, items, None, None, "whole", thr, a.device, imgsz=a.imgsz)
    res = {"weights": str(a.weights), "imgsz": a.imgsz, "operating_threshold": thr, "clean": clean, "seen": {}, "unseen": {}}
    for group, fams in (("seen", SEEN), ("unseen", UNSEEN)):
        for fam, levels in fams.items():
            for sev, lvl in zip(SEVERITIES, levels):
                res[group][f"{fam}/{sev}"], _ = evaluate_condition(model, items, fam, lvl, "whole", thr, a.device, imgsz=a.imgsz)
    for group in ("seen", "unseen"):
        v = [x["mAP50_95"] for x in res[group].values()]
        r = [x["loc_recall"] for x in res[group].values()]
        res[f"{group}_mean_mAP50_95"] = float(np.mean(v))
        res[f"{group}_mean_loc_recall"] = float(np.mean(r))
        res[f"{group}_relative_robustness"] = float(np.mean(v) / clean["mAP50_95"]) if clean["mAP50_95"] else None
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("seen", "unseen")}, indent=1))


if __name__ == "__main__":
    main()
