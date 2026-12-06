"""Dataset helpers: locate HBFMID / FracAtlas, write a runtime data YAML, count files.

The source dataset is never modified. The runtime YAML only points at the original folders.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

from . import CLASS_NAMES

KAGGLE_HBFMID = ("/kaggle/input/datasets/nithoukhan2/hbfmid/"
                 "Human Bone Fractures Multi-modal Image Dataset (HBFMID)/Bone Fractures Detection")
KAGGLE_FRACATLAS = "/kaggle/input/datasets/nithoukhan/fracatlasfigshare"
EXPECTED = {"train": 1347, "valid": 128, "test": 64}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _is_hbfmid(p: Path) -> bool:
    return all((p / s / "images").is_dir() and (p / s / "labels").is_dir() for s in EXPECTED)


def list_tree(base: str = "/kaggle/input", depth: int = 4, max_lines: int = 80) -> str:
    """Folder listing (folders only) to help diagnose a missing dataset."""
    lines, base_p = [], Path(base)
    if not base_p.exists():
        return f"{base} does not exist"
    for dirpath, dirnames, _ in os.walk(base_p):
        rel = Path(dirpath).relative_to(base_p)
        if len(rel.parts) >= depth:
            dirnames[:] = []
        lines.append("  " * len(rel.parts) + (rel.name or str(base_p)) + "/")
        leaf = [d for d in dirnames if d in {"images", "labels"}]
        for d in sorted(leaf):  # show, but do not descend into, image/label folders
            lines.append("  " * (len(rel.parts) + 1) + d + "/")
        dirnames[:] = sorted(d for d in dirnames if d not in {"images", "labels"})
        if len(lines) >= max_lines:
            lines.append("  ...")
            break
    return "\n".join(lines)


def find_hbfmid(root: str | None = None, search_base: str = "/kaggle/input") -> Path:
    """Return the HBFMID detection folder (contains train/valid/test with images/ and labels/).

    Tries the given root, then the expected Kaggle path, then any folder under /kaggle/input with that layout.
    """
    cands = [c for c in (root, KAGGLE_HBFMID) if c]
    for c in cands:
        if _is_hbfmid(Path(c)):
            return Path(c)
    if Path(search_base).exists():
        for dirpath, dirnames, _ in os.walk(search_base):
            p = Path(dirpath)
            if _is_hbfmid(p):
                return p
            if len(p.relative_to(search_base).parts) > 6:
                dirnames[:] = []
    raise FileNotFoundError(
        "HBFMID detection folder (train/valid/test with images/ and labels/) not found.\n"
        "Fix: in the Kaggle editor, 'Add Input' -> search 'hbfmid' -> add dataset nithoukhan2/hbfmid, then rerun.\n"
        f"Tried: {cands} and every folder under {search_base}.\nWhat is mounted now:\n{list_tree(search_base)}")


def find_fracatlas(root: str | None = None) -> Path | None:
    """Return the FracAtlas folder that contains dataset.csv, or None."""
    for base in [b for b in (root, KAGGLE_FRACATLAS, "/kaggle/input") if b]:
        hits = sorted(glob.glob(str(Path(base) / "**" / "dataset.csv"), recursive=True))
        hits = [h for h in hits if (Path(h).parent / "images" / "Fractured").is_dir()]
        if hits:
            return Path(hits[0]).parent
    return None


def _is_grazpedwri(p: Path) -> bool:
    return ((p / "summary.json").is_file() and (p / "images" / "train").is_dir() and (p / "labels" / "val").is_dir()
            and "fracture" in (p / "data.yaml").read_text() if (p / "data.yaml").is_file() else False)


def find_grazpedwri(root: str | None = None, search_base: str = "/kaggle/input") -> Path:
    """Folder made by scripts/prepare_grazpedwri.py (fracture-only GRAZPEDWRI-DX, used only for pretraining)."""
    for c in [c for c in (root, "../GRAZPEDWRI-DX_fracture640") if c]:
        if _is_grazpedwri(Path(c)):
            return Path(c).resolve()
    if Path(search_base).exists():
        for dirpath, dirnames, _ in os.walk(search_base):
            p = Path(dirpath)
            if _is_grazpedwri(p):
                return p
            dirnames[:] = [d for d in dirnames if d not in {"images", "labels"}]
            if len(p.relative_to(search_base).parts) > 6:
                dirnames[:] = []
    raise FileNotFoundError(
        "Fracture-only GRAZPEDWRI-DX folder (summary.json, data.yaml, images/, labels/) not found.\n"
        "Fix: 'Add Input' -> your uploaded dataset 'grazpedwri-dx-fracture640', then rerun.\n"
        f"What is mounted now:\n{list_tree(search_base)}")


def scale_yolo_line(line: str, sx: float, sy: float) -> str:
    """Enlarge one YOLO box about its centre by (sx, sy), clipped to the image."""
    c, x, y, w, h = line.split()
    x, y, w, h = map(float, (x, y, w, h))
    x1, x2 = max(0.0, x - w * sx / 2), min(1.0, x + w * sx / 2)
    y1, y2 = max(0.0, y - h * sy / 2), min(1.0, y + h * sy / 2)
    return f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def write_grazpedwri_yaml(root: Path, out_path: Path, box_scale=None) -> Path:
    """Data YAML for the pretraining set. box_scale = (sx, sy): M1c box-style harmonisation; the labels are rewritten
    with every box enlarged about its centre (images are linked, not copied), in a folder next to out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if box_scale:
        import shutil
        sx, sy = map(float, box_scale)
        new = out_path.parent / "grazpedwri_harmonised"
        for sp in ("train", "val"):
            img = new / "images" / sp  # a real folder of per-file links: Ultralytics resolves folder links, which would
            img.mkdir(parents=True, exist_ok=True)  # send it back to the original (unscaled) labels
            for f in (root / "images" / sp).iterdir():
                dst = img / f.name
                if dst.exists():
                    continue
                try:
                    os.symlink(f.resolve(), dst)
                except OSError:
                    try:
                        os.link(f, dst)  # Windows without symlink rights (same drive)
                    except OSError:
                        shutil.copy2(f, dst)
            lab = new / "labels" / sp
            lab.mkdir(parents=True, exist_ok=True)
            for f in (root / "labels" / sp).glob("*.txt"):
                lines = [scale_yolo_line(ln, sx, sy) for ln in f.read_text().splitlines() if len(ln.split()) == 5]
                (lab / f.name).write_text("\n".join(lines) + ("\n" if lines else ""))
        root = new
    out_path.write_text(f'path: "{root.as_posix()}"\ntrain: "images/train"\nval: "images/val"\nnc: 1\n'
                        "names: ['fracture']\n", encoding="utf-8")
    return out_path


def find_weights(spec: str, search=("/kaggle/input", "results/weights", "experiments/weights")) -> str:
    """Resolve 'find:<RUN_ID>' to the file <RUN_ID>_best.pt (Kaggle input or local); any other value is returned as is."""
    if not (isinstance(spec, str) and spec.startswith("find:")):
        return spec
    name = spec[5:] + "_best.pt"
    repo = Path(__file__).resolve().parents[2]
    for base in search:
        b = Path(base) if Path(base).is_absolute() else repo / base
        hits = sorted(glob.glob(str(b / "**" / name), recursive=True)) if b.exists() else []
        if hits:
            return hits[0]
    raise FileNotFoundError(f"weights '{name}' not found under {list(search)}. Fix: 'Add Input' -> the output of the "
                            f"pretraining notebook (it contains weights/{name}), then rerun.")


def count_split(root: Path) -> dict:
    out = {}
    for s in EXPECTED:
        imgs = [p for p in (root / s / "images").iterdir() if p.suffix.lower() in IMG_EXT]
        lbls = list((root / s / "labels").glob("*.txt"))
        boxes = sum(len([ln for ln in p.read_text().splitlines() if ln.strip()]) for p in lbls)
        out[s] = {"images": len(imgs), "labels": len(lbls), "boxes": boxes}
    return out


def write_data_yaml(root: Path, out_path: Path, train_subset: str | None = None) -> Path:
    """Write an Ultralytics data YAML with absolute paths to the untouched dataset.

    train_subset: optional text file with training image file names (one per line, from configs/subsets/);
    the YAML then trains on that fixed subset of the official train split. Validation/test are unchanged.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_entry = '"train/images"'
    if train_subset:
        names = [n.strip() for n in Path(train_subset).read_text().splitlines() if n.strip()]
        lst = out_path.parent / "train_subset_paths.txt"
        lst.write_text("\n".join((root / "train" / "images" / n).as_posix() for n in names) + "\n")
        missing = [n for n in names if not (root / "train" / "images" / n).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} subset images not found, e.g. {missing[:3]}")
        train_entry = f'"{lst.resolve().as_posix()}"'
    lines = [
        f'path: "{root.as_posix()}"',
        f"train: {train_entry}",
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
