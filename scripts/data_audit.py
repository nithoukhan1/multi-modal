"""HBFMID 'Bone Fractures Detection' dataset audit (read-only).

Usage (local):
    python scripts/data_audit.py --root "E:/PhD/Admitted/Research/Project 3/HBFMID/Bone Fractures Detection" --out reports/data_audit
Usage (Kaggle):
    python scripts/data_audit.py --root "/kaggle/input/datasets/nithoukhan2/hbfmid/Human Bone Fractures Multi-modal Image Dataset (HBFMID)/Bone Fractures Detection" --out /kaggle/working/data_audit

The script never modifies the dataset. It writes CSV/JSON summaries and a few figures.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = ["train", "valid", "test"]
NAMES = ['Comminuted', 'Greenstick', 'Healthy', 'Linear', 'Oblique Displaced', 'Oblique',
         'Segmental', 'Spiral', 'Transverse Displaced', 'Transverse']
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def source_stem(fname: str) -> str:
    """Roboflow export name 'X_jpg.rf.<hash>.jpg' -> 'X_jpg' (source filename key)."""
    return re.sub(r"\.rf\.[0-9a-f]+\.[a-z]+$", "", fname)


def modality_hint(stem: str) -> str:
    s = stem.lower()
    if "mri" in s:
        return "MRI(name)"
    if "xr" in s or "x_ray" in s or "xray" in s:
        return "Xray(name)"
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images, boxes, issues = [], [], []
    for sp in SPLITS:
        idir, ldir = root / sp / "images", root / sp / "labels"
        img_files = sorted(p for p in idir.iterdir() if p.suffix.lower() in IMG_EXT)
        lbl_stems = {p.stem for p in ldir.glob("*.txt")}
        for p in img_files:
            if p.stem not in lbl_stems:
                issues.append({"split": sp, "file": p.name, "issue": "missing_label"})
        for s in lbl_stems - {p.stem for p in img_files}:
            issues.append({"split": sp, "file": s, "issue": "orphan_label"})
        for p in img_files:
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            with Image.open(p) as im:
                w, h, mode = im.width, im.height, im.mode
                arr = np.asarray(im.convert("RGB"), dtype=np.int16)
                chroma = float(np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean())
                g = np.asarray(im.convert("L"), dtype=np.float32)
            stem = source_stem(p.name)
            lab = (ldir / (p.stem + ".txt"))
            rows = []
            if lab.exists():
                for ln, line in enumerate(lab.read_text().strip().splitlines()):
                    parts = line.split()
                    if not parts:
                        continue
                    if len(parts) != 5:
                        issues.append({"split": sp, "file": p.name, "issue": f"bad_line_{ln}:{line[:40]}"})
                        continue
                    c = int(float(parts[0]))
                    x, y, bw, bh = map(float, parts[1:])
                    bad = not (0 <= c < len(NAMES)) or not all(0 <= v <= 1 for v in (x, y, bw, bh)) or bw <= 0 or bh <= 0
                    if bad:
                        issues.append({"split": sp, "file": p.name, "issue": f"invalid_box_{ln}:{line[:60]}"})
                    edge = (x - bw / 2 < -1e-3) or (x + bw / 2 > 1 + 1e-3) or (y - bh / 2 < -1e-3) or (y + bh / 2 > 1 + 1e-3)
                    rows.append(dict(split=sp, file=p.name, cls=c, name=NAMES[c] if 0 <= c < 10 else "?",
                                     xc=x, yc=y, w=bw, h=bh, area=bw * bh, aspect=(bw / bh if bh > 0 else np.nan),
                                     px_area=bw * w * bh * h, out_of_frame=edge))
            boxes.extend(rows)
            images.append(dict(split=sp, file=p.name, stem=stem, modality_hint=modality_hint(stem), sha256=sha,
                               width=w, height=h, mode=mode, chroma=chroma, mean=float(g.mean()), std=float(g.std()),
                               n_boxes=len(rows), n_classes=len({r["cls"] for r in rows}),
                               classes=";".join(sorted({r["name"] for r in rows}))))

    # ---------- summaries ----------
    summ = {"root": str(root), "n_images": {}, "n_boxes": {}, "issues": len(issues)}
    for sp in SPLITS:
        summ["n_images"][sp] = sum(i["split"] == sp for i in images)
        summ["n_boxes"][sp] = sum(b["split"] == sp for b in boxes)
    summ["image_sizes"] = Counter(f'{i["width"]}x{i["height"]}' for i in images).most_common()
    summ["image_modes"] = Counter(i["mode"] for i in images).most_common()
    summ["empty_label_images"] = [(i["split"], i["file"]) for i in images if i["n_boxes"] == 0]
    summ["multi_box_images"] = sum(i["n_boxes"] > 1 for i in images)
    summ["multi_class_images"] = sum(i["n_classes"] > 1 for i in images)
    summ["max_boxes_per_image"] = max(i["n_boxes"] for i in images)
    summ["boxes_out_of_frame"] = sum(b["out_of_frame"] for b in boxes)

    # class x split box/image counts
    cls_tab = []
    for c, n in enumerate(NAMES):
        row = {"id": c, "class": n}
        for sp in SPLITS:
            row[f"{sp}_boxes"] = sum(1 for b in boxes if b["split"] == sp and b["cls"] == c)
            row[f"{sp}_images"] = len({b["file"] for b in boxes if b["split"] == sp and b["cls"] == c})
        row["total_boxes"] = sum(row[f"{sp}_boxes"] for sp in SPLITS)
        a = np.array([b["area"] for b in boxes if b["cls"] == c])
        ar = np.array([b["aspect"] for b in boxes if b["cls"] == c])
        row["median_area_norm"] = float(np.median(a)) if len(a) else None
        row["median_aspect_w_over_h"] = float(np.median(ar)) if len(ar) else None
        px = np.array([b["px_area"] for b in boxes if b["cls"] == c])
        row["small_lt32sq"] = int((px < 32 ** 2).sum())
        row["medium"] = int(((px >= 32 ** 2) & (px < 96 ** 2)).sum())
        row["large_ge96sq"] = int((px >= 96 ** 2).sum())
        cls_tab.append(row)
    tot = sum(r["total_boxes"] for r in cls_tab)
    mx, mn = max(r["train_boxes"] for r in cls_tab), min(r["train_boxes"] for r in cls_tab)
    summ["total_boxes"] = tot
    summ["train_imbalance_ratio_max_over_min"] = mx / mn if mn else None

    # source-stem families and modality hints
    stems_by_split = defaultdict(set)
    for i in images:
        stems_by_split[i["split"]].add(i["stem"])
    summ["unique_source_stems"] = {sp: len(stems_by_split[sp]) for sp in SPLITS}
    summ["unique_source_stems_total"] = len(set().union(*stems_by_split.values()))
    summ["modality_hint_by_split"] = {sp: Counter(i["modality_hint"] for i in images if i["split"] == sp) for sp in SPLITS}
    summ["grayscale_like_images(chroma<1)"] = {sp: sum(1 for i in images if i["split"] == sp and i["chroma"] < 1) for sp in SPLITS}

    # exact duplicates
    sha_groups = defaultdict(list)
    for i in images:
        sha_groups[i["sha256"]].append((i["split"], i["file"]))
    summ["exact_duplicate_groups"] = [v for v in sha_groups.values() if len(v) > 1]

    # within-train family sizes (augmentation multiplicity)
    fam = Counter(i["stem"] for i in images if i["split"] == "train")
    summ["train_images_per_stem"] = dict(sorted(Counter(fam.values()).items()))

    # ---------- write ----------
    import csv

    def wcsv(name, rows):
        if not rows:
            return
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    wcsv("class_distribution.csv", cls_tab)
    wcsv("image_manifest.csv", images)
    wcsv("boxes.csv", boxes)
    wcsv("issues.csv", issues or [{"split": "", "file": "", "issue": "none"}])
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))

    # ---------- figures ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        xs = np.arange(len(NAMES))
        bot = np.zeros(len(NAMES))
        for sp, col in zip(SPLITS, ["#4C78A8", "#F58518", "#54A24B"]):
            v = np.array([r[f"{sp}_boxes"] for r in cls_tab])
            ax.bar(xs, v, bottom=bot, label=sp, color=col)
            bot += v
        ax.set_xticks(xs, NAMES, rotation=35, ha="right")
        ax.set_ylabel("boxes")
        ax.set_title("HBFMID box count per class and split")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_class_distribution.png", dpi=150)

        fig, ax = plt.subplots(figsize=(9, 4))
        data = [[b["area"] for b in boxes if b["cls"] == c] for c in range(10)]
        ax.boxplot(data, showfliers=False)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(1, 11), NAMES, rotation=35, ha="right")
        ax.set_ylabel("normalized box area (log)")
        ax.set_title("Box area per class")
        fig.tight_layout()
        fig.savefig(out / "fig_box_area.png", dpi=150)

    except Exception as e:  # figures are optional
        print("figure error:", e)

    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
