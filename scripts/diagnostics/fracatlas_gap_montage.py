"""Side-by-side sample montage: HBFMID validation X-rays vs FracAtlas fractured X-rays, with ground-truth boxes."""
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def tile(p, lab, size=320, color=(255, 60, 60)):
    im = Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    if lab.exists():
        for ln in lab.read_text().split("\n"):
            q = ln.split()
            if len(q) == 5:
                c, x, y, w, h = int(float(q[0])), *map(float, q[1:])
                d.rectangle([(x - w / 2) * size, (y - h / 2) * size, (x + w / 2) * size, (y + h / 2) * size],
                            outline=(60, 200, 60) if c == 2 else color, width=2)
    return im


def grid(tiles, cols, out):
    size = tiles[0].size[0]
    rows = (len(tiles) + cols - 1) // cols
    g = Image.new("RGB", (cols * size, rows * size))
    for i, t in enumerate(tiles):
        g.paste(t, ((i % cols) * size, (i // cols) * size))
    g.save(out, quality=88)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/fracatlas_gap")
    random.seed(0)
    hb = Path("../Bone Fractures Detection/valid")
    hi = [p for p in sorted((hb / "images").iterdir()) if "mri" not in p.name.lower()]
    grid([tile(p, hb / "labels" / (p.stem + ".txt")) for p in random.sample(hi, 12)], 4, out / "sample_hbfmid.jpg")
    fa = Path("../FracAtlas (FigShare)/FracAtlas")
    fi = sorted((fa / "images" / "Fractured").iterdir())
    grid([tile(p, fa / "Annotations" / "YOLO" / (p.stem + ".txt")) for p in random.sample(fi, 12)], 4,
         out / "sample_fracatlas.jpg")
