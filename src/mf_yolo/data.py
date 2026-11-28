"""Dataset helpers: locate HBFMID / FracAtlas, write a runtime data YAML, count files.

The source dataset is never modified. The runtime YAML only points at the original folders.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

from . import CLASS_NAMES

KAGGLE_HBFMID = ("/kaggle/input/datasets/nithoukhan2/hbfmid/"
                 "Human Bone Fractures Multi-modal Image Dataset (HBFMID)/Bone Fractures Detection")
KAGGLE_FRACATLAS = "/kaggle/input/datasets/nithoukhan/fracatlasfigshare"
EXPECTED = {"train": 1347, "valid": 128, "test": 64}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def find_hbfmid(root: str | None = None) -> Path:
    """Return the 'Bone Fractures Detection' folder (must contain train/valid/test)."""
    cands = [root] if root else [KAGGLE_HBFMID]
    cands += glob.glob("/kaggle/input/**/Bone Fractures Detection", recursive=True)
    for c in cands:
        if c and all((Path(c) / s / "images").is_dir() for s in EXPECTED):
            return Path(c)
    raise FileNotFoundError(f"HBFMID 'Bone Fractures Detection' folder not found. Tried: {cands}")


def find_fracatlas(root: str | None = None) -> Path | None:
    """Return the FracAtlas folder that contains dataset.csv, or None."""
    base = root or KAGGLE_FRACATLAS
    hits = sorted(glob.glob(str(Path(base) / "**" / "dataset.csv"), recursive=True))
    return Path(hits[0]).parent if hits else None


def count_split(root: Path) -> dict:
    out = {}
    for s in EXPECTED:
        imgs = [p for p in (root / s / "images").iterdir() if p.suffix.lower() in IMG_EXT]
        lbls = list((root / s / "labels").glob("*.txt"))
        boxes = sum(len([ln for ln in p.read_text().splitlines() if ln.strip()]) for p in lbls)
        out[s] = {"images": len(imgs), "labels": len(lbls), "boxes": boxes}
    return out


def write_data_yaml(root: Path, out_path: Path) -> Path:
    """Write an Ultralytics data YAML with absolute paths to the untouched dataset."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'path: "{root.as_posix()}"',
        'train: "train/images"',
        'val: "valid/images"',
        'test: "test/images"',
        f"nc: {len(CLASS_NAMES)}",
        "names: [" + ", ".join(f"'{n}'" for n in CLASS_NAMES) + "]",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def check_counts(counts: dict) -> list[str]:
    """Return a list of problems (empty if counts match the official release)."""
    probs = []
    for s, n in EXPECTED.items():
        c = counts[s]
        if c["images"] != n:
            probs.append(f"{s}: {c['images']} images, expected {n}")
        if c["labels"] != c["images"]:
            probs.append(f"{s}: {c['labels']} label files for {c['images']} images")
    return probs


if __name__ == "__main__":
    r = find_hbfmid()
    print(json.dumps(count_split(r), indent=1))
