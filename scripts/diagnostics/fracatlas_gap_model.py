"""FracAtlas failure check, part B: what makes an HBFMID-trained YOLO11n fail on FracAtlas?

Fracture-agnostic evaluation (all nine fracture classes -> "fracture"; Healthy dropped), FracAtlas fractured images
(EXIF-rotated files skipped, as in mf_yolo.evaluate). Conditions:

  base        stretch to 640 x 640 (HBFMID preprocessing; the Kaggle notebook's protocol)
  letterbox   keep aspect ratio, 640
  autolevels  grey levels stretched (0.5th..99.5th percentile -> 0..255), then base
  clahe       CLAHE (clip 2.0, 8 x 8 tiles), then base
  histmatch   grey-level histogram matched to the pooled HBFMID X-ray histogram, then base
  tiles2/3    image cut into 2 x 2 / 3 x 3 overlapping tiles (25 %), each at 640, merged with the full image (NMS)
  oracle_zoom one crop per ground-truth box, sized so the box covers the HBFMID median share of the image (13.8 % of
              the side), random offset; uses the ground truth, so it is an upper bound for "scale + field of view"

AP is reported at IoU 0.10 / 0.25 / 0.50 and AP50-95; a large AP10 vs AP50 gap means boxes are found but drawn
differently (annotation style). Also recall by body part and by box size, and false positives per normal image.

    PYTHONPATH="<ul220>;src" python scripts/diagnostics/fracatlas_gap_model.py --weights results/weights/B2_yolo11n_scratch_s1_best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

from mf_yolo.evaluate import fracatlas_items, iou_matrix, read_yolo_labels  # noqa: E402

HEALTHY = 2
IOUV = np.array([0.10, 0.25] + list(np.linspace(0.5, 0.95, 10)))
PARTS = ["hand", "leg", "hip", "shoulder"]
HB_MEDIAN_SIDE = 0.138  # sqrt of the median relative area of HBFMID fracture boxes (part A)


# ------------------------------------------------------------------------------------------- images
def load_gray(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("L"))


def to_bgr(g: np.ndarray) -> np.ndarray:
    return np.repeat(g[:, :, None], 3, axis=2).copy()


def autolevels(g):
    lo, hi = np.percentile(g, 0.5), np.percentile(g, 99.5)
    return np.clip((g.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def clahe(g):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def hb_cdf(root: Path) -> np.ndarray:
    h = np.zeros(256)
    for split in ("train", "valid", "test"):
        for p in sorted((root / split / "images").iterdir()):
            if "mri" not in p.name.lower():
                h += np.bincount(load_gray(p).ravel(), minlength=256)
    return np.cumsum(h) / h.sum()


def histmatch(g, ref_cdf):
    c = np.cumsum(np.bincount(g.ravel(), minlength=256)) / g.size
    lut = np.searchsorted(ref_cdf, c).clip(0, 255).astype(np.uint8)
    return lut[g]


# -------------------------------------------------------------------------------------- prediction
class Predictor:
    def __init__(self, weights, device=None):
        from ultralytics import YOLO
        self.model, self.device = YOLO(str(weights)), device

    def __call__(self, arrays, imgsz=640):
        res = self.model.predict(arrays, conf=0.001, iou=0.7, imgsz=imgsz, max_det=300, device=self.device,
                                 verbose=False)
        out = []
        for r in res:
            b = r.boxes
            out.append((b.cls.cpu().numpy().astype(int), b.xyxy.cpu().numpy(), b.conf.cpu().numpy()))
        return out


def fracture_only(cls, box, conf, nms=0.7):
    k = cls != HEALTHY
    box, conf = box[k], conf[k]
    if len(conf) == 0:
        return box.reshape(-1, 4), conf
    keep = torchvision.ops.nms(torch.from_numpy(box).float(), torch.from_numpy(conf).float(), nms).numpy()
    keep = keep[:300]
    return box[keep], conf[keep]


def predict_stretch(pred, grays, size=640):
    """Stretch each grey image to size x size; boxes returned in native pixels."""
    arrs = [to_bgr(cv2.resize(g, (size, size), interpolation=cv2.INTER_LINEAR)) for g in grays]
    out = []
    for g, (c, b, f) in zip(grays, pred(arrs, size)):
        h, w = g.shape
        b = b * np.array([w / size, h / size, w / size, h / size], dtype=np.float32)
        out.append(fracture_only(c, b, f))
    return out


def predict_letterbox(pred, grays, size=640):
    out = []
    for g, (c, b, f) in zip(grays, pred([to_bgr(g) for g in grays], size)):
        out.append(fracture_only(c, b, f))
    return out


def tiles_of(h, w, n, overlap=0.25):
    th, tw = h / (n - (n - 1) * overlap), w / (n - (n - 1) * overlap)
    ys = [int(round(i * th * (1 - overlap))) for i in range(n)]
    xs = [int(round(i * tw * (1 - overlap))) for i in range(n)]
    return [(x, y, min(int(round(x + tw)), w), min(int(round(y + th)), h)) for y in ys for x in xs]


def predict_tiles(pred, grays, n):
    out = []
    full = predict_stretch(pred, grays)
    for g, (fb, ff) in zip(grays, full):
        h, w = g.shape
        crops = tiles_of(h, w, n)
        res = predict_stretch(pred, [g[y0:y1, x0:x1] for x0, y0, x1, y1 in crops])
        boxes, confs = [fb], [ff]
        for (x0, y0, _, _), (b, f) in zip(crops, res):
            boxes.append(b + np.array([x0, y0, x0, y0], dtype=np.float32))
            confs.append(f)
        b, f = np.concatenate(boxes), np.concatenate(confs)
        out.append(fracture_only(np.zeros(len(f), int), b, f, nms=0.5))
    return out


# -------------------------------------------------------------------------------------- evaluation
def match_tp(pb, pf, gb):
    from ultralytics.utils.metrics import _match_iou
    o = np.argsort(-pf)
    pb, pf = pb[o], pf[o]
    if len(pf) == 0:
        return np.zeros((0, len(IOUV)), bool), pf
    if len(gb) == 0:
        return np.zeros((len(pf), len(IOUV)), bool), pf
    return _match_iou(iou_matrix(gb, pb), IOUV), pf


def ap_table(recs):
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([r[0] for r in recs])
    conf = np.concatenate([r[1] for r in recs])
    ngt = sum(r[2] for r in recs)
    if ngt == 0:
        return {}
    out = ap_per_class(tp, conf, np.zeros(len(conf)), np.zeros(ngt), names={0: "fracture"})
    ap = out[5][0]
    return {"AP10": float(ap[0]), "AP25": float(ap[1]), "AP50": float(ap[2]), "AP75": float(ap[7]),
            "AP50_95": float(ap[2:].mean()), "n_gt": int(ngt)}


def best_iou(pb, pf, gb, thr):
    """Per GT box: highest IoU with any prediction of confidence >= thr."""
    k = pf >= thr
    if len(gb) == 0:
        return np.zeros(0)
    if k.sum() == 0:
        return np.zeros(len(gb))
    return iou_matrix(gb, pb[k]).max(1)


def size_bin(px):
    return "<24px" if px < 24 else "24-48px" if px < 48 else "48-96px" if px < 96 else ">=96px"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--thr", type=float, default=None, help="operating confidence (default: from eval_val.json)")
    ap.add_argument("--hbfmid", default="../Bone Fractures Detection")
    ap.add_argument("--fracatlas", default="../FracAtlas (FigShare)/FracAtlas")
    ap.add_argument("--conditions", default="base,letterbox,autolevels,clahe,histmatch,tiles2,tiles3,oracle_zoom,"
                                            "oracle_zoom_autolevels")
    ap.add_argument("--normals", default="base,autolevels,tiles2,tiles3")
    ap.add_argument("--out", default="experiments/fracatlas_gap")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    random.seed(0)
    tag = Path(a.weights).stem.replace("_best", "")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    thr = a.thr
    if thr is None:
        ev = Path("experiments/results") / tag / "eval_val.json"
        thr = json.loads(ev.read_text())["operating_threshold"] if ev.exists() else 0.25

    meta = {r["image_id"]: r for r in csv.DictReader(open(Path(a.fracatlas) / "dataset.csv"))}
    items = list(fracatlas_items(a.fracatlas))
    frac = [(p, l) for p, l, f in items if f]
    norm = [(p, l) for p, l, f in items if not f]
    pred = Predictor(a.weights, a.device)
    ref = hb_cdf(Path(a.hbfmid)) if "histmatch" in a.conditions else None

    def prep(cond, g):
        if "autolevels" in cond:
            return autolevels(g)
        if cond == "clahe":
            return clahe(g)
        if cond == "histmatch":
            return histmatch(g, ref)
        return g

    def run(cond, pairs):
        """Returns list of (pred boxes, conf, gt boxes, file) in native pixels."""
        res = []
        for i in range(0, len(pairs), 32):
            chunk = pairs[i:i + 32]
            grays = [load_gray(p) for p, _ in chunk]
            gts = [read_yolo_labels(l, g.shape[1], g.shape[0])[1] for (_, l), g in zip(chunk, grays)]
            if cond.startswith("oracle_zoom"):
                for (p, _), g, gb in zip(chunk, grays, gts):
                    h, w = g.shape
                    for b in gb:
                        side = np.sqrt((b[2] - b[0]) * (b[3] - b[1])) / HB_MEDIAN_SIDE
                        side = int(min(max(side, 1.3 * max(b[2] - b[0], b[3] - b[1]), 64), h, w))
                        cx = (b[0] + b[2]) / 2 + random.uniform(-0.2, 0.2) * side
                        cy = (b[1] + b[3]) / 2 + random.uniform(-0.2, 0.2) * side
                        x0 = int(np.clip(cx - side / 2, 0, max(w - side, 0)))
                        y0 = int(np.clip(cy - side / 2, 0, max(h - side, 0)))
                        x0 = int(min(x0, b[0])) if b[2] - x0 > side else x0
                        y0 = int(min(y0, b[1])) if b[3] - y0 > side else y0
                        crop = prep(cond, g[y0:y0 + side, x0:x0 + side])
                        c = (gb[:, 0] + gb[:, 2]) / 2, (gb[:, 1] + gb[:, 3]) / 2
                        inside = (c[0] >= x0) & (c[0] < x0 + side) & (c[1] >= y0) & (c[1] < y0 + side)
                        g2 = gb[inside] - np.array([x0, y0, x0, y0], dtype=np.float32)
                        g2 = np.clip(g2, 0, side)
                        (pb, pf), = predict_stretch(pred, [crop])
                        res.append((pb, pf, g2, p.name))
                continue
            gg = [prep(cond, g) for g in grays]
            if cond == "letterbox":
                pr = predict_letterbox(pred, gg)
            elif cond.startswith("tiles"):
                pr = predict_tiles(pred, gg, int(cond[-1]))
            else:
                pr = predict_stretch(pred, gg)
            res += [(pb, pf, gb, p.name) for (pb, pf), gb, (p, _) in zip(pr, gts, chunk)]
        return res

    report = {"weights": a.weights, "operating_threshold": thr, "n_fractured": len(frac), "n_normal": len(norm),
              "conditions": {}}
    per_box = []
    for cond in a.conditions.split(","):
        rows = run(cond, frac)
        recs = []
        for pb, pf, gb, f in rows:
            tp, pf2 = match_tp(pb, pf, gb)
            recs.append((tp, pf2, len(gb)))
        r = ap_table(recs)
        # recall at the operating threshold, IoU >= 0.5 and >= 0.1, by part and box size
        by = {}
        for pb, pf, gb, f in rows:
            bi = best_iou(pb, pf, gb, thr)
            m = meta.get(f, {})
            part = "+".join(k for k in PARTS if m.get(k) == "1") or "unknown"
            part = part if part in PARTS else "mixed"
            hw = "hardware" if m.get("hardware") == "1" else "no_hardware"
            g640 = np.sqrt((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]))
            for j, v in enumerate(bi):
                if cond.startswith("oracle"):
                    px = 640 * HB_MEDIAN_SIDE
                else:
                    with Image.open(Path(a.fracatlas) / "images" / "Fractured" / f) as im:
                        W, H = im.size
                    px = float(np.sqrt((gb[j, 2] - gb[j, 0]) * 640 / W * (gb[j, 3] - gb[j, 1]) * 640 / H))
                per_box.append({"weights": tag, "condition": cond, "file": f, "part": part, "hardware": hw,
                                "px640": px, "best_iou": float(v), "native_px": float(g640[j])})
                for key in ("all", "part:" + part, "hw:" + hw, "size:" + size_bin(px)):
                    d = by.setdefault(key, [0, 0, 0])
                    d[0] += 1
                    d[1] += int(v >= 0.5)
                    d[2] += int(v >= 0.1)
        r["recall_at_thr"] = {k: {"n": v[0], "R50": v[1] / v[0], "R10": v[2] / v[0]} for k, v in sorted(by.items())}
        if cond in a.normals.split(","):
            nr = run(cond, norm)
            fp = [int((pf >= thr).sum()) for _, pf, _, _ in nr]
            r["fp_per_normal_image"] = float(np.mean(fp))
            r["normal_images_with_fp"] = float(np.mean([x > 0 for x in fp]))
        report["conditions"][cond] = r
        print(cond, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                                if k != "recall_at_thr"}), "| R50/R10 all:",
              round(r["recall_at_thr"]["all"]["R50"], 3), round(r["recall_at_thr"]["all"]["R10"], 3), flush=True)
    (out / f"model_{tag}.json").write_text(json.dumps(report, indent=1))
    with open(out / f"boxes_{tag}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, list(per_box[0].keys()))
        wr.writeheader()
        wr.writerows(per_box)


if __name__ == "__main__":
    main()
