"""Build the fracture-prior pretraining set from GRAZPEDWRI-DX (Nagy et al., Scientific Data 2022).

* Keeps only the 'fracture' boxes (class 3 of the 9 GRAZPEDWRI-DX classes) as one class "fracture";
  images without a fracture box are kept as negatives.
* 16-bit PNG -> 8-bit, longest side resized to 640 px, JPEG quality 95 (the training input size; keeps the Kaggle
  upload small).
* Split by PATIENT (never by image): 95 % train / 5 % val (val only monitors pretraining; it is not a benchmark).

    python scripts/prepare_grazpedwri.py --src "../GRAZPEDWRI-DX" --out "../GRAZPEDWRI-DX_fracture640"
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

FRACTURE = 3
SIZE = 640


def split_of(patient_id: str, val_pct: int = 5) -> str:
    h = int(hashlib.md5(f"grazpedwri-{patient_id}".encode()).hexdigest(), 16) % 100
    return "val" if h < val_pct else "train"


def convert(job):
    """Returns the number of fracture boxes, or -1 if the source PNG cannot be decoded (image skipped)."""
    src, dst_img, lab_src, dst_lab = job
    if not (Path(dst_img).exists() and Path(dst_lab).exists()):
        try:
            write_image(src, dst_img)
        except OSError:
            Path(dst_img).unlink(missing_ok=True)
            return -1
    return write_label(lab_src, dst_lab)


def write_image(src, dst_img):
    im = Image.open(src)
    a = np.asarray(im, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    a = ((a - lo) * 255.0 / max(hi - lo, 1.0)).clip(0, 255).astype(np.uint8)
    g = Image.fromarray(a, mode="L")
    w, h = g.size
    s = SIZE / max(w, h)
    if s < 1:
        g = g.resize((round(w * s), round(h * s)), Image.BILINEAR)
    g.save(dst_img, quality=95)


def write_label(lab_src, dst_lab):
    n = 0
    lines = []
    if Path(lab_src).exists():
        for ln in Path(lab_src).read_text().split("\n"):
            q = ln.split()
            if len(q) == 5 and int(float(q[0])) == FRACTURE:
                lines.append("0 " + " ".join(q[1:]))
                n += 1
    Path(dst_lab).write_text("\n".join(lines) + ("\n" if lines else ""))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../GRAZPEDWRI-DX")
    ap.add_argument("--out", default="../GRAZPEDWRI-DX_fracture640")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="first N images only (testing)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    meta = {r["filestem"]: r for r in csv.DictReader(open(src / "dataset.csv", encoding="utf-8-sig"))}
    pngs = sorted(p for part in sorted(src.glob("images_part*")) for p in part.glob("*.png"))
    if a.limit:
        pngs = pngs[:a.limit]
    jobs, rows = [], []
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    for p in pngs:
        m = meta[p.stem]
        sp = split_of(m["patient_id"])
        jobs.append((str(p), str(out / "images" / sp / (p.stem + ".jpg")),
                     str(src / "folder_structure" / "yolov5" / "labels" / (p.stem + ".txt")),
                     str(out / "labels" / sp / (p.stem + ".txt"))))
        rows.append((p.stem, m["patient_id"], sp))
    with ProcessPoolExecutor(a.workers) as ex:
        nbox = list(ex.map(convert, jobs, chunksize=32))
    bad = [r[0] for r, n in zip(rows, nbox) if n < 0]
    for stem in bad:  # an unreadable image must not leave a label behind
        for sp in ("train", "val"):
            (out / "labels" / sp / (stem + ".txt")).unlink(missing_ok=True)
    rows, nbox = zip(*[(r, n) for r, n in zip(rows, nbox) if n >= 0]) if len(bad) < len(rows) else ((), ())
    with open(out / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filestem", "patient_id", "split", "fracture_boxes"])
        w.writerows([(*r, n) for r, n in zip(rows, nbox)])
    summ = {}
    for sp in ("train", "val"):
        sel = [n for (_, _, s), n in zip(rows, nbox) if s == sp]
        summ[sp] = {"images": len(sel), "patients": len({r[1] for r in rows if r[2] == sp}),
                    "images_with_fracture": sum(n > 0 for n in sel), "fracture_boxes": sum(sel)}
    (out / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['fracture']\n")
    summ["unreadable_source_images_skipped"] = bad
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    (out / "README.txt").write_text(
        "Fracture-only, 8-bit, 640 px version of GRAZPEDWRI-DX (Nagy E, Janisch M, Hrzic F, Sorantin E, Tschauner S. "
        "A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine learning. Sci Data 9, 222 (2022); "
        "figshare 10.6084/m9.figshare.14825193). Split by patient (95/5). Built by scripts/prepare_grazpedwri.py of "
        "github.com/nithoukhan1/multi-modal.\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
