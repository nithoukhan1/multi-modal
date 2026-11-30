"""ECR-Frac training-free diagnostics on HBFMID validation (no training, test set untouched).

D00 (clean validation baseline): accuracy, fracture localisation recall, subtype accuracy among localised boxes.
D01 (whole-image corruption): the same metrics under blur / noise / low contrast / low resolution, 3 severities.
D02 (fracture region vs surrounding context vs area-matched random patch): the same corruptions applied only
     inside the fracture boxes (+10% margin), only outside them, or inside random boxes of the same sizes.

Gate G1 (ECR region-vs-context go/no-go) is evaluated by `gate_g1.py` from the JSON this script writes.

Usage:
    python -m ecr_frac.diagnostics --weights w.pt --root "<Bone Fractures Detection>" --out d.json [--device 0]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from mf_yolo import HEALTHY_ID
from mf_yolo.data import IMG_EXT, find_hbfmid
from mf_yolo.evaluate import evaluate_rows, iou_matrix, read_yolo_labels

FAMILIES = {  # severity levels: mild, moderate, severe (images are 640x640, intensities scaled to 0..1)
    "blur": [1.5, 3.0, 6.0],         # Gaussian sigma in pixels
    "noise": [0.03, 0.06, 0.12],     # Gaussian noise std
    "contrast": [0.7, 0.5, 0.3],     # keep this fraction of contrast around the image mean
    "lowres": [2, 4, 8],             # downsample factor, then upsample back
}
SEVERITIES = ["mild", "moderate", "severe"]
MODES = ["whole", "region", "context", "random"]
MARGIN = 0.10      # protective margin around each fracture box (fraction of box size per side)
FEATHER = 4.0      # Gaussian feathering of mask edges (pixels)


def corrupt(img: np.ndarray, family: str, level, rng: np.random.Generator) -> np.ndarray:
    """img float32 HxWx3 in [0,1] -> corrupted image (whole image)."""
    if family == "blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=level)
    if family == "noise":
        g = rng.normal(0.0, level, img.shape[:2]).astype(np.float32)[..., None]  # same noise on 3 channels
        return np.clip(img + g, 0, 1)
    if family == "contrast":
        m = img.mean()
        return np.clip(m + (img - m) * level, 0, 1)
    if family == "lowres":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, w // level), max(1, h // level)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(family)


def box_mask(boxes: np.ndarray, h: int, w: int, margin: float = MARGIN) -> np.ndarray:
    m = np.zeros((h, w), np.float32)
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        xa, ya = int(max(0, x1 - margin * bw)), int(max(0, y1 - margin * bh))
        xb, yb = int(min(w, x2 + margin * bw)), int(min(h, y2 + margin * bh))
        m[ya:yb, xa:xb] = 1.0
    return m


def feather(m: np.ndarray) -> np.ndarray:
    return np.clip(cv2.GaussianBlur(m, (0, 0), sigmaX=FEATHER), 0, 1) if FEATHER > 0 else m


def random_matched_boxes(boxes: np.ndarray, h: int, w: int, avoid: np.ndarray, rng: np.random.Generator):
    """Boxes with the same sizes as `boxes`, placed at random where they do not touch the fracture region."""
    out = []
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        best, best_ov = None, 2.0
        for _ in range(200):
            nx = rng.uniform(0, max(1.0, w - bw)); ny = rng.uniform(0, max(1.0, h - bh))
            cand = np.array([nx, ny, nx + bw, ny + bh])
            ov = avoid[int(ny):int(ny + bh), int(nx):int(nx + bw)].mean() if bw >= 1 and bh >= 1 else 0
            if ov < best_ov:
                best, best_ov = cand, ov
            if ov == 0:
                break
        out.append(best)
    return np.array(out, np.float32).reshape(-1, 4), best_ov


def load_items(root: Path):
    items = []
    for p in sorted((root / "valid" / "images").iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        img = cv2.imread(str(p))[:, :, ::-1].astype(np.float32) / 255.0  # RGB 0..1
        h, w = img.shape[:2]
        gc, gb = read_yolo_labels(root / "valid" / "labels" / (p.stem + ".txt"), w, h)
        items.append({"file": p.name, "img": img, "gt_cls": gc, "gt_box": gb})
    return items


def build_masks(items, seed: int = 0):
    """Region / context / random masks per image (fixed seed, identical for every model)."""
    rng = np.random.default_rng(seed)
    overlaps = []
    for it in items:
        h, w = it["img"].shape[:2]
        fb = it["gt_box"][it["gt_cls"] != HEALTHY_ID]
        it["has_fracture"] = len(fb) > 0
        if not it["has_fracture"]:
            continue
        hard = box_mask(fb, h, w)
        rb, ov = random_matched_boxes(fb, h, w, hard, rng)
        overlaps.append(float(ov))
        it["mask"] = {"region": feather(hard), "context": feather(1.0 - hard), "random": feather(box_mask(rb, h, w))}
        it["area"] = {k: float(v.mean()) for k, v in it["mask"].items()}
    return {"random_mask_overlap_with_region_mean": float(np.mean(overlaps)) if overlaps else None}


def apply(it, family, level, mode, rng):
    img = it["img"]
    full = corrupt(img, family, level, rng)
    if mode == "whole":
        return full
    m = it["mask"][mode][..., None]
    return img * (1 - m) + full * m


def predict(model, arrays, device=None, imgsz=640):
    res = model.predict([(a[:, :, ::-1] * 255).round().clip(0, 255).astype(np.uint8) for a in arrays],
                        conf=0.001, iou=0.7, imgsz=imgsz, max_det=300, device=device, verbose=False)
    return [(r.boxes.cls.cpu().numpy().astype(int), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
            for r in res]


def loc_and_subtype(rows, thr):
    """Fracture localisation recall (any fracture class, IoU>=0.5, conf>=thr) and subtype accuracy among localised."""
    n = loc = sub = 0
    for r in rows:
        keep = (r["cls"] != HEALTHY_ID) & (r["conf"] >= thr)
        pc, pb = r["cls"][keep], r["box"][keep]
        for c, b in zip(r["gt_cls"], r["gt_box"]):
            if c == HEALTHY_ID:
                continue
            n += 1
            if len(pc) == 0:
                continue
            ious = iou_matrix(b[None], pb)[0]
            j = int(ious.argmax())
            if ious[j] >= 0.5:
                loc += 1
                sub += int(pc[j] == c)
    return {"n_fracture_boxes": n, "n_localised": loc, "loc_recall": loc / n if n else None,
            "subtype_acc": sub / loc if loc else None}


def evaluate_condition(model, items, family, level, mode, thr, device, seed=0):
    rng = np.random.default_rng(seed)
    use = [it for it in items if mode == "whole" or it["has_fracture"]]
    arrays = [it["img"] if family is None else apply(it, family, level, mode, rng) for it in use]
    rows = []
    for i in range(0, len(use), 32):
        for it, (c, b, f) in zip(use[i:i + 32], predict(model, arrays[i:i + 32], device)):
            rows.append({"cls": c, "box": b, "conf": f, "gt_cls": it["gt_cls"], "gt_box": it["gt_box"]})
    std = evaluate_rows(rows)
    frac_map = {c: 0 for c in range(10) if c != HEALTHY_ID}
    agn = evaluate_rows(rows, frac_map, ["fracture"], nc=1)
    out = {"n_images": len(use), "mAP50": std.get("mAP50"), "mAP50_95": std.get("mAP50_95"),
           "fracture_AP50": agn.get("mAP50"), "fracture_AP50_95": agn.get("mAP50_95")}
    out.update(loc_and_subtype(rows, thr))
    return out, agn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask-seed", type=int, default=0)
    a = ap.parse_args()
    from ultralytics import YOLO
    t0 = time.time()
    root = find_hbfmid(a.root)
    items = load_items(root)
    info = build_masks(items, a.mask_seed)
    model = YOLO(a.weights)
    res = {"weights": str(a.weights), "families": FAMILIES, "margin": MARGIN, "feather_px": FEATHER,
           "mask_info": info, "n_val_images": len(items),
           "n_images_with_fracture": sum(it["has_fracture"] for it in items),
           "mean_mask_area": {k: float(np.mean([it["area"][k] for it in items if it["has_fracture"]]))
                              for k in ("region", "context", "random")}}
    # D00 clean; operating threshold = class-agnostic F1-best confidence on clean validation
    clean_all, agn = evaluate_condition(model, items, None, None, "whole", 0.25, a.device)
    thr = agn.get("f1_best_conf") or 0.25
    clean_all, _ = evaluate_condition(model, items, None, None, "whole", thr, a.device)
    clean_frac, _ = evaluate_condition(model, items, None, None, "region", thr, a.device)  # same subset as D02
    res["operating_threshold"] = thr
    res["D00_clean"] = {"all_images": clean_all, "fracture_images": clean_frac}
    res["D01_whole"], res["D02"] = {}, {}
    for fam, levels in FAMILIES.items():
        for sev, lvl in zip(SEVERITIES, levels):
            key = f"{fam}/{sev}"
            res["D01_whole"][key], _ = evaluate_condition(model, items, fam, lvl, "whole", thr, a.device)
            res["D02"][key] = {m: evaluate_condition(model, items, fam, lvl, m, thr, a.device)[0]
                               for m in ("region", "context", "random")}
            print(key, {m: (round(v["loc_recall"], 3), round(v["subtype_acc"] or 0, 3)) for m, v in res["D02"][key].items()},
                  flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("written", a.out, res["seconds"], "s")


if __name__ == "__main__":
    main()
