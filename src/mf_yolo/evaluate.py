"""Evaluation from saved weights: standard, group-level, class-agnostic and within-pair metrics.

Used for (a) HBFMID validation/test metrics beyond Ultralytics' defaults, (b) the FracAtlas
generalization test (class-agnostic, zero-shot). Identical procedure for every model.

Examples:
    python -m mf_yolo.evaluate --weights best.pt --dataset hbfmid --split valid --out eval_val.json
    python -m mf_yolo.evaluate --weights best.pt --dataset fracatlas --thr-from eval_val.json --out eval_fracatlas.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # FracAtlas contains ~59 slightly truncated JPEGs (all readable)

from . import CLASS_NAMES, HEALTHY_ID
from .data import IMG_EXT, find_fracatlas, find_hbfmid

GROUP_OF = {0: 1, 6: 1,                      # multifragmentary
            1: 2, 3: 2,                      # incomplete
            4: 0, 5: 0, 7: 0, 8: 0, 9: 0,    # simple
            HEALTHY_ID: 3}                   # healthy (kept separate)
GROUP_NAMES = ["simple", "multifragmentary", "incomplete", "healthy"]
PAIRS = {"transverse": (9, 8), "oblique": (5, 4)}   # (not displaced, displaced)
IOUV = np.linspace(0.5, 0.95, 10)


# ---------------------------------------------------------------------------------- io
def read_yolo_labels(path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    cls, boxes = [], []
    if path.exists():
        for ln in path.read_text().split("\n"):
            p = ln.split()
            if len(p) == 5:
                c, x, y, bw, bh = int(float(p[0])), *map(float, p[1:])
                cls.append(c)
                boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return np.array(cls, dtype=int), np.array(boxes, dtype=np.float32).reshape(-1, 4)


def hbfmid_items(split: str, root=None):
    r = find_hbfmid(root)
    for p in sorted((r / split / "images").iterdir()):
        if p.suffix.lower() in IMG_EXT:
            yield p, r / split / "labels" / (p.stem + ".txt"), None


EXCLUDED = []  # images skipped by fracatlas_items (reported in the output JSON)


def fracatlas_items(root=None):
    """FracAtlas images. Images with an EXIF orientation tag other than 1 (25 files) are skipped, because it is
    unknown whether their box annotations refer to the stored or the rotated pixels."""
    r = find_fracatlas(root)
    if r is None:
        raise FileNotFoundError("FracAtlas not found")
    lab = r / "Annotations" / "YOLO"
    for sub, frac in (("Fractured", True), ("Non_fractured", False)):
        for p in sorted((r / "images" / sub).iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            with Image.open(p) as im:
                if im.getexif().get(274, 1) != 1:
                    EXCLUDED.append(f"{sub}/{p.name}")
                    continue
            yield p, lab / (p.stem + ".txt"), frac


# ---------------------------------------------------------------------------- matching
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred_cls, pred_box, gt_cls, gt_box) -> np.ndarray:
    """Greedy matching per IoU threshold (same rule as Ultralytics' validator). Returns (N, 10) bool."""
    from ultralytics.engine.validator import _match_iou
    if len(pred_cls) == 0:
        return np.zeros((0, len(IOUV)), dtype=bool)
    if len(gt_cls) == 0:
        return np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    iou = iou_matrix(gt_box, pred_box) * (gt_cls[:, None] == pred_cls[None, :])
    return _match_iou(iou, IOUV)


def remap_nms(cls, box, conf, mapping: dict, iou_thr=0.7):
    """Map classes (dropping unmapped ones) and re-run NMS per new class, keeping the best score."""
    import torchvision
    keep = np.array([c in mapping for c in cls], dtype=bool)
    cls, box, conf = np.array([mapping[c] for c in cls[keep]], dtype=int), box[keep], conf[keep]
    if len(cls) == 0:
        return cls, box, conf
    k = torchvision.ops.batched_nms(torch.from_numpy(box).float(), torch.from_numpy(conf).float(),
                                    torch.from_numpy(cls), iou_thr).numpy()
    return cls[k], box[k], conf[k]


def ap_summary(records, nc: int, names: list[str]) -> dict:
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([r["tp"] for r in records]) if records else np.zeros((0, 10))
    conf = np.concatenate([r["conf"] for r in records])
    pcls = np.concatenate([r["pcls"] for r in records])
    tcls = np.concatenate([r["tcls"] for r in records])
    if len(tcls) == 0:
        return {}
    out = ap_per_class(tp, conf, pcls, tcls, names={i: n for i, n in enumerate(names)})
    p, r, ap, ucls, f1_curve, x = out[2], out[3], out[5], out[6], out[9], out[10]
    per = {names[int(c)]: {"AP50": float(ap[i, 0]), "AP50_95": float(ap[i].mean()), "P": float(p[i]),
                           "R": float(r[i]), "n_gt": int((tcls == c).sum())} for i, c in enumerate(ucls)}
    best_thr = float(x[f1_curve.mean(0).argmax()]) if len(f1_curve) else None
    return {"mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()), "per_class": per,
            "f1_best_conf": best_thr}


# ---------------------------------------------------------------------------------- main
def _stretch(p: Path, size: int) -> np.ndarray:
    """Resize to size x size ignoring aspect ratio (HBFMID's own Roboflow 'stretch' preprocessing); BGR array."""
    with Image.open(p) as im:
        a = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
    return a[:, :, ::-1].copy()


def run(weights, items, conf=0.001, iou=0.7, imgsz=640, max_det=300, device=None, stretch=False):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    rows = []
    items = list(items)
    for i in range(0, len(items), 32):
        chunk = items[i:i + 32]
        src = [_stretch(p, imgsz) for p, _, _ in chunk] if stretch else [str(p) for p, _, _ in chunk]
        res = model.predict(src, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, device=device, verbose=False)
        for (p, lab, frac), r in zip(chunk, res):
            h, w = r.orig_shape
            gcls, gbox = read_yolo_labels(lab, w, h)
            b = r.boxes
            rows.append({"file": p.name, "fractured": frac, "gt_cls": gcls, "gt_box": gbox,
                         "cls": b.cls.cpu().numpy().astype(int), "box": b.xyxy.cpu().numpy(),
                         "conf": b.conf.cpu().numpy()})
    return rows


def evaluate_rows(rows, mapping=None, names=None, nc=10):
    recs = []
    for r in rows:
        pc, pb, pf, gc, gb = r["cls"], r["box"], r["conf"], r["gt_cls"], r["gt_box"]
        if mapping is not None:
            pc, pb, pf = remap_nms(pc, pb, pf, mapping)
            keep = np.array([c in mapping for c in gc], dtype=bool)
            gc, gb = np.array([mapping[c] for c in gc[keep]], dtype=int), gb[keep]
        o = np.argsort(-pf)
        pc, pb, pf = pc[o], pb[o], pf[o]
        recs.append({"tp": match(pc, pb, gc, gb), "conf": pf, "pcls": pc, "tcls": gc})
    return ap_summary(recs, nc, names or CLASS_NAMES)


def within_pair_accuracy(rows, thr: float) -> dict:
    """Among GT boxes of a pair (e.g. T/TD) localised (IoU>=0.5) by a same-pattern prediction with conf>=thr,
    the fraction whose displacement label is correct."""
    out = {}
    for name, (nd, d) in PAIRS.items():
        hit = correct = total = 0
        for r in rows:
            m = np.isin(r["cls"], [nd, d]) & (r["conf"] >= thr)
            pc, pb = r["cls"][m], r["box"][m]
            for c, b in zip(r["gt_cls"], r["gt_box"]):
                if c not in (nd, d):
                    continue
                total += 1
                if len(pc) == 0:
                    continue
                ious = iou_matrix(b[None], pb)[0]
                j = ious.argmax()
                if ious[j] >= 0.5:
                    hit += 1
                    correct += int(pc[j] == c)
        out[name] = {"gt_boxes": total, "localised": hit, "displacement_correct": correct,
                     "accuracy": correct / hit if hit else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset", choices=["hbfmid", "fracatlas"], default="hbfmid")
    ap.add_argument("--split", default="valid", choices=["valid", "test", "train"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--thr-from", default=None, help="eval JSON of HBFMID validation (supplies the threshold)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--imgsz", type=int, default=640, help="inference size; use the training size of the model")
    ap.add_argument("--letterbox", action="store_true",
                    help="FracAtlas: keep aspect ratio (default: stretch to 640x640 like HBFMID preprocessing)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    frac_map = {c: 0 for c in range(10) if c != HEALTHY_ID}
    res = {"weights": str(a.weights), "dataset": a.dataset, "imgsz": a.imgsz}
    if a.dataset == "hbfmid":
        rows = run(a.weights, hbfmid_items(a.split, a.root), device=a.device, imgsz=a.imgsz)
        res["split"] = a.split
        res["standard"] = evaluate_rows(rows)
        res["group"] = evaluate_rows(rows, GROUP_OF, GROUP_NAMES, nc=4)
        res["fracture_agnostic"] = evaluate_rows(rows, frac_map, ["fracture"], nc=1)
        thr = res["fracture_agnostic"].get("f1_best_conf") or 0.25
        res["operating_threshold"] = thr
        res["within_pair"] = within_pair_accuracy(rows, thr)
    else:
        rows = run(a.weights, fracatlas_items(a.root), device=a.device, stretch=not a.letterbox, imgsz=a.imgsz)
        res["resize"] = ("letterbox" if a.letterbox else "stretch") + f"_{a.imgsz}"
        thr = json.loads(Path(a.thr_from).read_text())["operating_threshold"] if a.thr_from else 0.25
        frac_rows = [r for r in rows if r["fractured"]]
        res["fracture_agnostic"] = evaluate_rows(frac_rows, frac_map, ["fracture"], nc=1)
        normals = [r for r in rows if not r["fractured"]]
        fp = [int(((r["cls"] != HEALTHY_ID) & (r["conf"] >= thr)).sum()) for r in normals]
        detected = [bool(((r["cls"] != HEALTHY_ID) & (r["conf"] >= thr)).any()) for r in frac_rows]
        res.update(excluded_exif_rotated=EXCLUDED, operating_threshold=thr, n_fractured=len(frac_rows), n_normal=len(normals),
                   fp_per_normal_image=float(np.mean(fp)) if fp else None,
                   image_sensitivity=float(np.mean(detected)) if detected else None,
                   image_specificity=float(np.mean([f == 0 for f in fp])) if fp else None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("standard", "group")}, indent=1)[:3000])


if __name__ == "__main__":
    main()
