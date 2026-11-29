"""Fixed low-data training subsets of the official HBFMID train split (validation/test untouched).

Sampling unit = Roboflow source family (an original image and its x3 augmented copies stay together).
At least one family per class is kept. Same subset for every model and seed (subset seed fixed = 0).
Usage: python scripts/make_subsets.py "<Bone Fractures Detection>" configs/subsets
"""
import collections, random, re, sys
from pathlib import Path

root, out = Path(sys.argv[1]) / "train", Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
fam = collections.defaultdict(list)
for p in sorted((root / "images").iterdir()):
    fam[re.sub(r"\.rf\.[0-9a-f]+\.[a-z]+$", "", p.name)].append(p.name)
fam_cls = {}
for stem, files in fam.items():
    cs = set()
    for f in files:
        for ln in (root / "labels" / (Path(f).stem + ".txt")).read_text().split("\n"):
            if ln.strip():
                cs.add(int(ln.split()[0]))
    fam_cls[stem] = cs
for frac in (0.25, 0.5):
    rng = random.Random(0)
    stems = sorted(fam)
    rng.shuffle(stems)
    k = round(frac * len(stems))
    chosen = stems[:k]
    for c in range(10):  # guarantee every class appears
        if not any(c in fam_cls[s] for s in chosen):
            chosen.append(next(s for s in stems[k:] if c in fam_cls[s]))
    files = sorted(f for s in chosen for f in fam[s])
    counts = collections.Counter()
    for f in files:
        for ln in (root / "labels" / (Path(f).stem + ".txt")).read_text().split("\n"):
            if ln.strip():
                counts[int(ln.split()[0])] += 1
    name = f"train_frac{int(frac * 100)}.txt"
    (out / name).write_text("\n".join(files) + "\n")
    print(name, "families", len(chosen), "images", len(files), "boxes/class", dict(sorted(counts.items())))
