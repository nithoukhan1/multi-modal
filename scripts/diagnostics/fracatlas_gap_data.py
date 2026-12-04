"""FracAtlas failure check, part A: compare the two datasets without any model.

Per image: original size, grey-level statistics, background fraction, sharpness at 640 px.
Per fracture box: relative size, aspect ratio, size in pixels at 640 px input, body part (FracAtlas).

    python scripts/diagnostics/fracatlas_gap_data.py --out experiments/fracatlas_gap
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageFilter

ImageFile.LOAD_TRUNCATED_IMAGES = True
HEALTHY = 2
PARTS = ["hand", "leg", "hip", "shoulder"]


def image_stats(p: Path) -> dict:
    with Image.open(p) as im:
        w, h = im.size
        exif = im.getexif().get(274, 1)
        g = im.convert("L")
        small = np.asarray(g.resize((640, 640), Image.BILINEAR), dtype=np.float32)
        lap = np.asarray(g.resize((640, 640), Image.BILINEAR).filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    a = small
    fg = a[a >= 20]
    return {"w": w, "h": h, "exif": exif, "mean": float(a.mean()), "std": float(a.std()),
            "p1": float(np.percentile(a, 1)), "p99": float(np.percentile(a, 99)),
            "bg_frac": float((a < 20).mean()), "fg_std": float(fg.std()) if fg.size else 0.0,
            "edge": float(lap[2:-2, 2:-2].mean())}


def yolo_boxes(lab: Path):
    out = []
    if lab.exists():
        for ln in lab.read_text().split("\n"):
            q = ln.split()
            if len(q) == 5:
                out.append((int(float(q[0])), *map(float, q[1:])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hbfmid", default="../Bone Fractures Detection")
    ap.add_argument("--fracatlas", default="../FracAtlas (FigShare)/FracAtlas")
    ap.add_argument("--out", default="experiments/fracatlas_gap")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs, boxes = [], []

    hb = Path(a.hbfmid)
    for split in ("train", "valid", "test"):
        for p in sorted((hb / split / "images").iterdir()):
            s = image_stats(p)
            mod = "MRI" if "mri" in p.name.lower() else "Xray"
            imgs.append({"dataset": "HBFMID", "split": split, "file": p.name, "modality": mod, **s})
            for c, x, y, bw, bh in yolo_boxes(hb / split / "labels" / (p.stem + ".txt")):
                boxes.append({"dataset": "HBFMID", "split": split, "file": p.name, "modality": mod, "cls": c,
                              "fracture": int(c != HEALTHY), "rel_w": bw, "rel_h": bh, "rel_area": bw * bh,
                              "px640": float(np.sqrt(bw * bh) * 640), "part": ""})

    fa = Path(a.fracatlas)
    meta = {r["image_id"]: r for r in csv.DictReader(open(fa / "dataset.csv"))}
    for sub in ("Fractured", "Non_fractured"):
        for p in sorted((fa / "images" / sub).iterdir()):
            m = meta.get(p.name, {})
            part = "+".join(k for k in PARTS if m.get(k) == "1") or "unknown"
            s = image_stats(p)
            imgs.append({"dataset": "FracAtlas", "split": sub, "file": p.name, "modality": "Xray", "part": part,
                         "hardware": m.get("hardware"), "view": "+".join(k for k in ("frontal", "lateral", "oblique")
                                                                         if m.get(k) == "1"), **s})
            for c, x, y, bw, bh in yolo_boxes(fa / "Annotations" / "YOLO" / (p.stem + ".txt")):
                boxes.append({"dataset": "FracAtlas", "split": sub, "file": p.name, "modality": "Xray", "cls": c,
                              "fracture": 1, "rel_w": bw, "rel_h": bh, "rel_area": bw * bh,
                              "px640": float(np.sqrt(bw * bh) * 640), "part": part, "img_w": s["w"],
                              "img_h": s["h"], "px_native": float(np.sqrt(bw * s["w"] * bh * s["h"]))})

    for name, rows in (("images.csv", imgs), ("boxes.csv", boxes)):
        keys = sorted({k for r in rows for k in r})
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, keys)
            wr.writeheader()
            wr.writerows(rows)

    def q(v):
        v = np.asarray(v, dtype=float)
        return {"n": int(v.size), "p10": float(np.percentile(v, 10)), "median": float(np.median(v)),
                "p90": float(np.percentile(v, 90)), "mean": float(v.mean())} if v.size else {}

    summ = {}
    groups = {"HBFMID_Xray": lambda r: r["dataset"] == "HBFMID" and r["modality"] == "Xray",
              "HBFMID_MRI": lambda r: r["dataset"] == "HBFMID" and r["modality"] == "MRI",
              "FracAtlas_fractured": lambda r: r["dataset"] == "FracAtlas" and r["split"] == "Fractured",
              "FracAtlas_normal": lambda r: r["dataset"] == "FracAtlas" and r["split"] == "Non_fractured"}
    for g, f in groups.items():
        sel = [r for r in imgs if f(r)]
        summ[g] = {"images": len(sel), **{k: q([r[k] for r in sel]) for k in
                                          ("w", "h", "mean", "std", "p1", "p99", "bg_frac", "fg_std", "edge")},
                   "aspect_h_over_w": q([r["h"] / r["w"] for r in sel])}
    bsel = {"HBFMID_fracture_boxes": [b for b in boxes if b["dataset"] == "HBFMID" and b["fracture"]],
            "HBFMID_healthy_boxes": [b for b in boxes if b["dataset"] == "HBFMID" and not b["fracture"]],
            "FracAtlas_boxes": [b for b in boxes if b["dataset"] == "FracAtlas"]}
    for g, sel in bsel.items():
        summ[g] = {"boxes": len(sel), **{k: q([b[k] for b in sel]) for k in ("rel_w", "rel_h", "rel_area", "px640")},
                   "aspect_h_over_w": q([b["rel_h"] / max(b["rel_w"], 1e-6) for b in sel])}
        if g.startswith("FracAtlas"):
            summ[g]["px_native"] = q([b["px_native"] for b in sel])
            summ[g]["by_part"] = {p: {"boxes": sum(b["part"] == p for b in sel),
                                      "px640_median": float(np.median([b["px640"] for b in sel if b["part"] == p]))}
                                  for p in sorted({b["part"] for b in sel})}
    fr = [r for r in imgs if r["dataset"] == "FracAtlas"]
    summ["FracAtlas_parts"] = {p: {"fractured": sum(r["part"] == p and r["split"] == "Fractured" for r in fr),
                                   "normal": sum(r["part"] == p and r["split"] != "Fractured" for r in fr)}
                               for p in sorted({r["part"] for r in fr})}
    summ["FracAtlas_hardware_fractured"] = sum(r.get("hardware") == "1" and r["split"] == "Fractured" for r in fr)
    (out / "data_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
