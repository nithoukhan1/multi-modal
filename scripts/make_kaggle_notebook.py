"""Writes the Kaggle notebooks.

    python scripts/make_kaggle_notebook.py notebooks/kaggle_train.ipynb               # HBFMID training (+ CV folds)
    python scripts/make_kaggle_notebook.py notebooks/kaggle_pretrain.ipynb --pretrain  # M1 pretraining on GRAZPEDWRI-DX
    python scripts/make_kaggle_notebook.py out.ipynb --runs "configs/A.yaml:3,configs/B.yaml:0:2" --title "..." --notes "..."
        # several runs one after another in one Kaggle session (config:seed[:fold]); used for Stage 1
"""
import json, sys

PRETRAIN = "--pretrain" in sys.argv
# --config <file> --title "<text>": a training notebook preset for one experiment (e.g. one FracPrior-YOLO module)
PRESET = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else "configs/B2_yolo11n_scratch.yaml"
TITLE = sys.argv[sys.argv.index("--title") + 1] if "--title" in sys.argv else "preflight + training (one run per saved version)"
RUNS = [r.split(":") for r in sys.argv[sys.argv.index("--runs") + 1].split(",")] if "--runs" in sys.argv else None
NOTES = sys.argv[sys.argv.index("--notes") + 1] if "--notes" in sys.argv else ""
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})



def runs_literal():
    rows = []
    for r in RUNS:
        fold = "None" if len(r) < 3 else (f'"{r[2]}"' if r[2].startswith("t") else r[2])
        rows.append(f'    ("{r[0]}", {int(r[1])}, {fold}),')
    return "\n".join(rows)


if RUNS:
    md("""
# HBFMID · {TITLE}

{NOTES}

**Before running**
1. *Add Input*: dataset `nithoukhan2/hbfmid` and dataset `nithoukhan/fracatlasfigshare`.
2. *Settings → Accelerator*: **GPU T4 x1**. *Internet*: **ON**. *Persistence*: off is fine.
3. Do not edit anything except, if you want, the `RUNS` list in cell 1.
4. **Save Version → Save & Run All (Commit)**. The runs in `RUNS` are trained one after another in this one session.
5. When it finishes, open the Output tab and download **every** `<RUN_ID>_report.zip` (one per run), then send them back.

If one run fails, the notebook still trains the others and stops with an error at the very end listing the failed runs.
""".replace("{NOTES}", NOTES))
    code("""
# 1. Settings: (config file, seed, fold). fold None = official split; 0-4 = grouped 5-fold cross-validation fold;
#    "t0"-"t4" = tuning fold (official training images only, the official validation and test images are not used)
RUNS = [
""" + runs_literal() + """
]
GIT_REF = "main"                          # branch or exact commit
ULTRALYTICS_VERSION = "8.4.220"           # pinned for the whole project
SMOKE = False                             # True = 1 epoch on 5% of images per run (pipeline test only)
""")
    code("""
# 2. Get the project code
import os, subprocess, sys, time
SESSION_START = time.time()  # Kaggle stops a session after 12 h; step 5 never starts a run that would not finish
REPO = "/tmp/multi-modal"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-q", "https://github.com/nithoukhan1/multi-modal.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "fetch", "-q", "--all"], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", GIT_REF], check=True)
COMMIT = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
print("commit:", COMMIT)
sys.path.insert(0, os.path.join(REPO, "src"))
os.chdir(REPO)
""")
    code("""
# 3. Install the pinned Ultralytics version
!pip install -q ultralytics=={ULTRALYTICS_VERSION}
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
assert ultralytics.__version__ == ULTRALYTICS_VERSION, "wrong Ultralytics version"
""")
    code("""
# 4. Preflight: GPU, HBFMID counts, FracAtlas, every config readable, pretrained weights if a config needs them
import json, glob, yaml
from pathlib import Path
from mf_yolo.data import find_hbfmid, count_split, check_counts, find_fracatlas, find_weights

pre = {"commit": COMMIT, "runs": RUNS}
pre["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x1"
root = find_hbfmid()
pre["hbfmid_root"] = str(root)
pre["hbfmid_counts"] = count_split(root)
problems = check_counts(pre["hbfmid_counts"])
assert not problems, f"HBFMID check failed: {problems}"
for cfg_file, seed, fold in RUNS:
    c = yaml.safe_load(open(cfg_file))
    w = c["train"].get("pretrained")
    if isinstance(w, str):
        pre.setdefault("pretrained_files", {})[cfg_file] = find_weights(w)
    if c.get("model_modules") == "litefracnet":  # the re-implemented model must build before hours of training
        import litefracnet
        litefracnet.register()
        from ultralytics.nn.tasks import DetectionModel
        m = DetectionModel(c["model"], nc=10, verbose=False)
        pre["litefracnet_parameters"] = sum(p.numel() for p in m.parameters())
        del m
fa = find_fracatlas()
pre["fracatlas_root"] = str(fa) if fa else None
print(json.dumps(pre, indent=1))
""")
    code("""
# 4b. Unit tests (stop if any fails)
r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"],
                   env=dict(os.environ, PYTHONPATH=os.path.join(REPO, "src")), capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-1000:])
assert r.returncode == 0, "unit tests failed"
pre["unit_tests"] = r.stdout.strip().splitlines()[-1]
""")
    code("""
# 5. Train every run in RUNS, then evaluate and package it. The HBFMID test set is NOT evaluated here.
import shutil, zipfile, time
RUNS_DIR = "/kaggle/working/runs"
env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
os.makedirs("/kaggle/working/weights", exist_ok=True)
failed, done = [], []

def run_one(cfg_file, seed, fold):
    cmd = [sys.executable, "-m", "mf_yolo.train", "--config", cfg_file, "--seed", str(seed),
           "--project", RUNS_DIR, "--data-root", str(root), "--device", "0"]
    if SMOKE:
        cmd.append("--smoke")
    tune = isinstance(fold, str)
    if fold is not None:
        cmd += ["--tune-fold", fold[1:]] if tune else ["--fold", str(fold)]
    subprocess.run(cmd, check=True, env=env)
    run_id = f"{yaml.safe_load(open(cfg_file))['id']}_s{seed}" + ("" if fold is None else f"_{fold}" if tune else f"_f{fold}") + ("_smoke" if SMOKE else "")
    run_dir = Path(RUNS_DIR) / run_id
    best = run_dir / "train" / "weights" / "best.pt"
    if fold is None:  # extra evaluation on the official split only: group AP, robustness, FracAtlas zero-shot
        size = ["--imgsz", str(yaml.safe_load(open(cfg_file))["train"]["imgsz"])]  # test at the training size
        ev = [sys.executable, "-m", "mf_yolo.evaluate", "--weights", str(best), "--device", "0"] + size
        subprocess.run(ev + ["--dataset", "hbfmid", "--split", "valid", "--root", str(root),
                             "--out", str(run_dir / "eval_val.json")], check=True, env=env)
        subprocess.run([sys.executable, "-m", "ecr_frac.robustness", "--weights", str(best), "--device", "0",
                        "--root", str(root), "--out", str(run_dir / "robust_val.json")] + size, check=True, env=env)
        if fa:
            subprocess.run(ev + ["--dataset", "fracatlas", "--root", str(fa.parent), "--thr-from", str(run_dir / "eval_val.json"),
                                 "--out", str(run_dir / "eval_fracatlas.json")], check=True, env=env)
    (run_dir / "preflight.json").write_text(json.dumps(dict(pre, this_run=[cfg_file, seed, fold]), indent=1))
    shutil.copy(best, f"/kaggle/working/weights/{run_id}_best.pt")
    zip_path = f"/kaggle/working/{run_id}_report.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in run_dir.rglob("*"):
            if p.is_file() and p.suffix not in {".pt", ".cache"}:
                z.write(p, p.relative_to(run_dir.parent))
    print("report:", zip_path, "|", open(run_dir / "val_metrics.json").read()[:300])
    return run_id

MAX_HOURS = 11.0          # leave time to save the Output before Kaggle's 12-hour limit
longest, skipped = 0.0, []
for cfg_file, seed, fold in RUNS:
    t0 = time.time()
    if done and (t0 - SESSION_START + 1.15 * longest) / 3600 > MAX_HOURS:
        skipped.append((cfg_file, seed, fold))
        print("SKIPPED (would pass the 12-hour limit):", cfg_file, seed, fold)
        continue
    try:
        done.append(run_one(cfg_file, seed, fold))
        longest = max(longest, time.time() - t0)
        print(f"DONE {done[-1]} in {(time.time() - t0) / 3600:.2f} h")
    except Exception as e:
        failed.append((cfg_file, seed, fold, repr(e)))
        print("FAILED", cfg_file, seed, fold, e)
""")
    code("""
# 6. Summary
print("finished:", done, "| total %.2f h" % ((time.time() - SESSION_START) / 3600))
if skipped:
    print("NOT RUN because of the time limit (run them in a new version with RUNS set to these):", skipped)
assert not failed, f"some runs failed: {failed}"
""")
    for c in cells:
        c["source"] = [ln.replace("{TITLE}", TITLE) for ln in c["source"]]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    print("written", sys.argv[1])
    sys.exit(0)

if PRETRAIN:
    md("""
# HBFMID · FracPrior-YOLO: fracture-prior pretraining on GRAZPEDWRI-DX (run once per pretraining config)

YOLO11n learns one class, "fracture", from the radiologist-drawn fracture boxes of GRAZPEDWRI-DX
(20,327 paediatric wrist X-rays). The result is the starting point of M1 (fracture-prior pretraining) on HBFMID.

**Before running**
1. *Add Input*: your uploaded dataset **grazpedwri-dx-fracture640** (made by `scripts/prepare_grazpedwri.py`).
2. *Settings → Accelerator*: **GPU T4 x1**. *Internet*: **ON**.
3. **Save Version → Save & Run All (Commit)**. Expected time: about 4 hours (80 epochs).
4. When it finishes: its Output (`weights/<CONFIG id>_s0_best.pt`) becomes an input of the training notebook.
   Download `<CONFIG id>_s0_report.zip` and send it back.
""")
    code("""
# 1. Settings
# M1c (box-style harmonised pretraining, current): configs/PRE_grazpedwri_fracture_harmonised_yolo11n.yaml
# M1 / M1b (original boxes, done 2026-12-05):     configs/PRE_grazpedwri_fracture_yolo11n.yaml
CONFIG = "configs/PRE_grazpedwri_fracture_harmonised_yolo11n.yaml"
SEED = 0
FOLD = None
GIT_REF = "main"
ULTRALYTICS_VERSION = "8.4.220"
SMOKE = False                             # True = 1 epoch on 5% of images (pipeline test only)
""")
else:
    md("""
# HBFMID · {TITLE}

**Before running**
1. *Add Input*: dataset `nithoukhan2/hbfmid` and dataset `nithoukhan/fracatlasfigshare`.
   Only for a config that starts from pretraining weights (`FP_M1...`): also add the dataset holding those weights
   (M1c: `PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt`). M2 and M3 start from scratch and need no extra input.
2. *Settings → Accelerator*: **GPU T4 x1** (avoid P100: Kaggle's current PyTorch build targets CUDA 13, which no longer supports it). *Internet*: **ON**.
3. Edit only cell 1 (`CONFIG`, `SEED`, and `FOLD` for grouped 5-fold cross-validation).
4. **Save Version → Save & Run All (Commit)**.
5. When it finishes, download `<RUN_ID>_report.zip` from the Output tab and send it back.

The notebook stops with an error if any preflight check fails. Weights stay in the notebook Output (`weights/`); the report zip has metrics, logs and plots only.
""")
    code("""
# 1. Settings (edit here only)
CONFIG = "{PRESET}"  # one file from configs/ (see experiments/REGISTRY.csv)
SEED = 0
FOLD = None                               # None = official split; 0, 1, 2, 3 or 4 = grouped 5-fold cross-validation fold
GIT_REF = "main"                          # branch or exact commit
ULTRALYTICS_VERSION = "8.4.220"           # pinned for the whole project
SMOKE = False                             # True = 1 epoch on 5% of images (pipeline test only)
""")

code("""
# 2. Get the project code
import os, subprocess, sys
REPO = "/tmp/multi-modal"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-q", "https://github.com/nithoukhan1/multi-modal.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "fetch", "-q", "--all"], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", GIT_REF], check=True)
COMMIT = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
print("commit:", COMMIT)
sys.path.insert(0, os.path.join(REPO, "src"))
os.chdir(REPO)
""")

code("""
# 3. Install the pinned Ultralytics version
!pip install -q ultralytics=={ULTRALYTICS_VERSION}
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
assert ultralytics.__version__ == ULTRALYTICS_VERSION, "wrong Ultralytics version"
""")

if PRETRAIN:
    code("""
# 4. Preflight: GPU and the fracture-only GRAZPEDWRI-DX folder (read-only checks)
import json, glob
from pathlib import Path
from mf_yolo.data import find_grazpedwri

pre = {"commit": COMMIT, "config": CONFIG, "seed": SEED}
pre["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x1"
root = find_grazpedwri()
pre["data_root"] = str(root)
pre["summary"] = json.loads((root / "summary.json").read_text())
for sp in ("train", "val"):
    n_img = len(glob.glob(str(root / "images" / sp / "*.jpg")))
    n_lab = len(glob.glob(str(root / "labels" / sp / "*.txt")))
    assert n_img == n_lab == pre["summary"][sp]["images"], f"{sp}: {n_img} images, {n_lab} labels, summary {pre['summary'][sp]}"
print(json.dumps(pre, indent=1))
""")
else:
    code("""
# 4. Preflight: GPU, HBFMID counts, FracAtlas presence, pretrained weights if the config needs them (read-only checks)
import json, glob, yaml
from pathlib import Path
from mf_yolo.data import find_hbfmid, count_split, check_counts, find_fracatlas, find_weights

pre = {"commit": COMMIT, "config": CONFIG, "seed": SEED, "fold": FOLD}
pre["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x1"

root = find_hbfmid()
pre["hbfmid_root"] = str(root)
pre["hbfmid_counts"] = count_split(root)
problems = check_counts(pre["hbfmid_counts"])
assert not problems, f"HBFMID check failed: {problems}"

w = yaml.safe_load(open(CONFIG))["train"].get("pretrained")
if isinstance(w, str):
    pre["pretrained_file"] = find_weights(w)  # stops here with a clear message if the pretraining output is missing

fa = find_fracatlas()
pre["fracatlas_root"] = str(fa) if fa else None
if fa:
    pre["fracatlas_images"] = len(glob.glob(str(fa / "images" / "**" / "*.*"), recursive=True))
    pre["fracatlas_fractured"] = len(glob.glob(str(fa / "images" / "Fractured" / "*")))
    pre["fracatlas_nonfractured"] = len(glob.glob(str(fa / "images" / "Non_fractured" / "*")))
    pre["fracatlas_yolo_labels"] = len(glob.glob(str(fa / "Annotations" / "YOLO" / "*.txt")))
else:
    print("WARNING: FracAtlas not found (needed later, not for this run)")

print(json.dumps(pre, indent=1))
""")

code("""
# 4b. Unit tests (stop if any fails)
r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"],
                   env=dict(os.environ, PYTHONPATH=os.path.join(REPO, "src")), capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-1000:])
assert r.returncode == 0, "unit tests failed"
pre["unit_tests"] = r.stdout.strip().splitlines()[-1]
""")

code("""
# 5. Train + validate. The HBFMID test set is NOT evaluated here.
RUNS = "/kaggle/working/runs"
cmd = [sys.executable, "-m", "mf_yolo.train", "--config", CONFIG, "--seed", str(SEED),
       "--project", RUNS, "--data-root", str(root), "--device", "0"]
if SMOKE:
    cmd.append("--smoke")
if FOLD is not None:
    cmd += ["--fold", str(FOLD)]
env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
subprocess.run(cmd, check=True, env=env)
import yaml
cfg_id = yaml.safe_load(open(CONFIG))["id"]
RUN_ID = f"{cfg_id}_s{SEED}" + (f"_f{FOLD}" if FOLD is not None else "") + ("_smoke" if SMOKE else "")
run_dir = Path(RUNS) / RUN_ID
best = run_dir / "train" / "weights" / "best.pt"
""")

if not PRETRAIN:
    code("""
# 5b. Extra evaluation from best.pt on the official split only (skipped for cross-validation folds):
#     group AP, corruption robustness, FracAtlas zero-shot. The test set is NOT used.
if FOLD is None:
    ev = [sys.executable, "-m", "mf_yolo.evaluate", "--weights", str(best), "--device", "0"]
    subprocess.run(ev + ["--dataset", "hbfmid", "--split", "valid", "--root", str(root),
                         "--out", str(run_dir / "eval_val.json")], check=True, env=env)
    subprocess.run([sys.executable, "-m", "ecr_frac.robustness", "--weights", str(best), "--device", "0", "--root", str(root),
                    "--out", str(run_dir / "robust_val.json")], check=True, env=env)
    if fa:
        subprocess.run(ev + ["--dataset", "fracatlas", "--root", str(fa.parent), "--thr-from", str(run_dir / "eval_val.json"),
                             "--out", str(run_dir / "eval_fracatlas.json")], check=True, env=env)
else:
    print("cross-validation fold: extra evaluations skipped")
""")

code("""
# 6. Package the report (no weights) and keep best.pt in Output
import shutil, zipfile
(run_dir / "preflight.json").write_text(json.dumps(pre, indent=1))

os.makedirs("/kaggle/working/weights", exist_ok=True)
shutil.copy(best, f"/kaggle/working/weights/{RUN_ID}_best.pt")

zip_path = f"/kaggle/working/{RUN_ID}_report.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in run_dir.rglob("*"):
        if p.is_file() and p.suffix not in {".pt", ".cache"}:
            z.write(p, p.relative_to(run_dir.parent))
print("report:", zip_path, round(os.path.getsize(zip_path) / 1e6, 2), "MB")
print(open(run_dir / "val_metrics.json").read()[:1500])
""")

for c in cells:  # fill the preset placeholders
    c["source"] = [ln.replace("{TITLE}", TITLE).replace("{PRESET}", PRESET) for ln in c["source"]]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
print("written", sys.argv[1])
