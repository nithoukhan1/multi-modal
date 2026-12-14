"""Writes notebooks/final_test.ipynb: the one-time test-set evaluation (notes/30). No arguments."""
import json
from pathlib import Path

CELLS = [("markdown", """# HBFMID: final one-time test-set evaluation

All 51 frozen models (notes/30). Every checkpoint must first reproduce its validation score; otherwise the notebook stops
and the test images are not read. **Run it once. Do not edit any cell.**

Inputs: `nithoukhan2/hbfmid`, the dataset with the 5 older weight files, and the Output of the 10 training notebooks
listed in notes/30. GPU T4, Internet on."""),
("code", """# 1. Code and pinned Ultralytics version
import os, subprocess, sys, shutil, json
REPO = "/tmp/multi-modal"
subprocess.run(["git", "clone", "-q", "https://github.com/nithoukhan1/multi-modal.git", REPO], check=True)
os.chdir(REPO)
print("commit:", subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
!pip install -q ultralytics==8.4.220
import torch
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4"
env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], check=True, env=env)"""),
("code", """# 2. Which weight files are attached?
from pathlib import Path
frozen = [e["run"] for e in json.load(open("experiments/final_test/frozen_models.json"))]
have = {p.name[:-len("_best.pt")] for p in Path("/kaggle/input").rglob("*_best.pt")}
missing = [r for r in frozen if r not in have]
print(f"{len(frozen) - len(missing)} of {len(frozen)} found. Missing: {missing}")
RETRAIN = {"ECR_M_ecr_frac_s0": ("configs/ECR_M_ecr_frac.yaml", 0)}  # its file was never downloaded; same seed, same result
other = [r for r in missing if r not in RETRAIN]
assert not other, f"STOP: attach the notebooks or dataset that hold these files (notes/30), then run again: {other}" """),
("code", """# 3. Recreate the one file that may be missing (about 1.3 h; skipped if it is attached)
EXTRA = "/kaggle/working/weights"
os.makedirs(EXTRA, exist_ok=True)
for r in missing:
    cfg, seed = RETRAIN[r]
    subprocess.run([sys.executable, "-m", "mf_yolo.train", "--config", cfg, "--seed", str(seed), "--project", "/tmp/runs",
                    "--device", "0"], check=True, env=env)
    shutil.copy(f"/tmp/runs/{r}/train/weights/best.pt", f"{EXTRA}/{r}_best.pt")"""),
("code", """# 4. Verify all checkpoints on validation, then evaluate all models once on the test split
OUT = "/kaggle/working/final_test"
r = subprocess.run([sys.executable, "-m", "mf_yolo.final_test", "--search", "/kaggle/input", EXTRA, "--out", OUT,
                    "--device", "0"], env=env)
shutil.rmtree(f"{OUT}/ultra", ignore_errors=True)
shutil.make_archive("/kaggle/working/final_test_report", "zip", "/kaggle/working", "final_test")
assert r.returncode == 0, "Stopped: read the PROBLEM lines above and send final_test_report.zip"
print("Download final_test_report.zip")""")]

nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                 **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell{i}"
Path("notebooks/final_test.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8", newline="\n")
print("written notebooks/final_test.ipynb")
