"""Grouped 5-fold cross-validation over all 1,539 HBFMID images (additional evidence beside the official split).

The publisher made three augmented versions of each training source image, and file names keep the source name before
Roboflow's ".rf.<hash>" suffix. Every image with the same source name goes to the same fold, so no version of a
source image is ever in both the training and the validation part of a fold.

Folds are fixed once (deterministic, balanced by image count and by boxes of every class) and stored in
configs/cv/hbfmid_grouped_5fold.csv, so every model uses exactly the same folds.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import CLASS_NAMES

SPLITS = ("train", "valid", "test")
K = 5
FOLD_FILE = Path(__file__).resolve().parents[2] / "configs" / "cv" / "hbfmid_grouped_5fold.csv"


def source_of(name: str) -> str:
    return name.split(".rf.")[0]


def build_folds(root: Path, k: int = K) -> list[tuple[str, str, str, int]]:
    """Return rows (split, file, source, fold). Greedy balanced assignment of source groups."""
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    boxes: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(CLASS_NAMES)))
    for sp in SPLITS:
        for p in sorted((root / sp / "images").iterdir()):
            src = source_of(p.name)
            groups[src].append((sp, p.name))
            lab = root / sp / "labels" / (p.stem + ".txt")
            if lab.exists():
                for ln in lab.read_text().split("\n"):
                    q = ln.split()
                    if len(q) == 5:
                        boxes[src][int(float(q[0]))] += 1
    total = sum(boxes.values())
    rank = {c: i for i, c in enumerate(np.argsort(total))}  # 0 = rarest class

    def rarest(g):
        present = [c for c in range(len(CLASS_NAMES)) if boxes[g][c] > 0]
        return min((rank[c] for c in present), default=len(CLASS_NAMES))

    # stratified group assignment: groups holding the rarest classes first, largest first
    order = sorted(groups, key=lambda g: (rarest(g), -len(groups[g]), g))
    inv = {i: c for c, i in rank.items()}
    fold_img = np.zeros(k)
    fold_box = np.zeros((k, len(CLASS_NAMES)))
    assign = {}
    for g in order:
        r = rarest(g)
        c = inv.get(r)
        key = [((fold_box[f][c] if c is not None else 0), fold_img[f]) for f in range(k)]
        f = min(range(k), key=lambda i: key[i])
        assign[g] = f
        fold_img[f] += len(groups[g])
        fold_box[f] += boxes[g]
    return [(sp, name, g, assign[g]) for g in sorted(groups) for sp, name in groups[g]]


def write_fold_file(root: Path, path: Path = FOLD_FILE) -> Path:
    rows = build_folds(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "fold"])
        w.writerows([(sp, n, f) for sp, n, _, f in rows])
    return path


def read_folds(path: Path = FOLD_FILE) -> list[tuple[str, str, str, int]]:
    with open(path) as f:
        return [(r["split"], r["file"], source_of(r["file"]), int(r["fold"])) for r in csv.DictReader(f)]


def write_fold_yaml(root: Path, fold: int, out_dir: Path, path: Path = FOLD_FILE, tune: bool = False) -> Path:
    """Data YAML for one fold: train = the other four folds, val = this fold (all from the untouched dataset).

    tune=True uses the official **training** images only (hyperparameter tuning: the official validation and test
    images are never read, so they stay untouched for the final comparison)."""
    rows = [r for r in read_folds(path) if not tune or r[0] == "train"]
    missing = [r for r in rows if not (root / r[0] / "images" / r[1]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} fold images not found, e.g. {missing[:2]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = [(root / sp / "images" / n).as_posix() for sp, n, _, f in rows if f != fold]
    va = [(root / sp / "images" / n).as_posix() for sp, n, _, f in rows if f == fold]
    (out_dir / "fold_train.txt").write_text("\n".join(tr) + "\n")
    (out_dir / "fold_val.txt").write_text("\n".join(va) + "\n")
    y = out_dir / f"hbfmid_{'tune' if tune else 'fold'}{fold}.yaml"
    y.write_text("\n".join([
        f'path: "{root.as_posix()}"',
        f'train: "{(out_dir / "fold_train.txt").resolve().as_posix()}"',
        f'val: "{(out_dir / "fold_val.txt").resolve().as_posix()}"',
        f"nc: {len(CLASS_NAMES)}",
        "names: [" + ", ".join(f"'{n}'" for n in CLASS_NAMES) + "]"]) + "\n", encoding="utf-8")
    return y


def fold_summary(root: Path, path: Path = FOLD_FILE) -> dict:
    rows = read_folds(path)
    out = {f: {"images": 0, "sources": set(), "boxes": np.zeros(len(CLASS_NAMES), int)} for f in range(K)}
    for sp, n, g, f in rows:
        out[f]["images"] += 1
        out[f]["sources"].add(g)
        lab = root / sp / "labels" / (Path(n).stem + ".txt")
        for ln in lab.read_text().split("\n") if lab.exists() else []:
            q = ln.split()
            if len(q) == 5:
                out[f]["boxes"][int(float(q[0]))] += 1
    return {f: {"images": v["images"], "sources": len(v["sources"]),
                "boxes": dict(zip(CLASS_NAMES, v["boxes"].tolist()))} for f, v in out.items()}


if __name__ == "__main__":
    import json
    import sys
    r = Path(sys.argv[1] if len(sys.argv) > 1 else "../Bone Fractures Detection")
    write_fold_file(r)
    print(json.dumps(fold_summary(r), indent=1))
