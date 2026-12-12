# 28 — Image-size study: YOLO11n and ECR-Frac at 640, 800 and 960 (plan, rules, Kaggle guide)

Date: 2026-12-12. Your decision: "yes we push it also we can add in article we tried different image size analysis".
This is step 1 of the tuning plan (`notes/27`). It has two uses: it picks the image size for the final runs, and it
becomes the image-size sensitivity study of the paper.

## 1. What is trained

| Model | 640 | 800 | 960 |
|---|---|---|---|
| YOLO11n (baseline) | `B2_yolo11n_flat` | `B2_yolo11n_flat_img800` | `B2_yolo11n_flat_img960` |
| ECR-Frac (region/context consistency) | `ECR_M_ecr_frac` | `ECR_M_ecr_frac_img800` | `ECR_M_ecr_frac_img960` |

Each is trained on 2 folds: 3 sizes × 2 models × 2 folds = **12 runs**. COCO start, 200 epochs, batch 16, seed 0.
The configs differ only in `imgsz` (unit test).

**Data:** only the 1,347 official training images. A fold trains on about 1,075 of them and compares the sizes on the
other 270 or so, grouped by original image (`--tune-fold`). The official validation and test images are not read, so
they stay clean for the final comparison. The scores here are therefore **not comparable** with our official-split
numbers (91.89 / 51.61 etc.); only the differences between sizes matter.

**ECR-Frac detail:** its blur, low-resolution and noise strengths are defined in pixels of a 640 image. At 800 and 960
they are scaled with the image, otherwise a larger size would also mean weaker corruption and the study would mix two
effects. At 640 nothing changes (unit test: identical output).

**GPU memory:** ECR-Frac processes two views per image. At 960 and batch 16 that would need about 17 GB, more than a T4
has, and Ultralytics would then silently halve the batch. Above 640 the two views are therefore back-propagated one
after the other. The loss and gradients are the same up to rounding (unit test), and memory falls to about 9 to 10 GB.

## 2. What to expect
HBFMID images are 640 × 640 at source, so a larger size adds no image detail. It only gives each fracture more cells in
the feature maps. Fractures in the folds are also not tiny: the median side is about 90 pixels and only 6 of 594 boxes
are below 32 pixels. A clear gain is possible but not the most likely result. "640 is sufficient" is equally useful for
the paper: it justifies the setting and the lower cost.

## 3. Rule (fixed before any result)
* A larger size is adopted for a model only if it gains **at least 1.0 mAP50-95** over 640 on the mean of both folds.
  Otherwise 640 stays. If both larger sizes pass, the one with the higher mean is taken.
* One seed on two folds is a screen, not proof: differences below about 1 to 2 points are within noise. The choice is
  confirmed on the official split with 5 paired seeds before any claim.
* A run that fell back to a smaller batch (out of memory) is rejected and repeated; the table script stops on it.
* If a larger size wins, the robustness and FracAtlas evaluations must also run at that size (they default to 640
  today); this is to be added before the confirmation runs.

## 4. Kaggle guide
There are two notebooks, one per fold, about 7 hours each (estimate). You can run both at the same time.

| Notebook | Contents |
|---|---|
| `notebooks/imgsz_A_fold0.ipynb` | both models × 640, 800, 960 on fold 0 (6 runs) |
| `notebooks/imgsz_B_fold1.ipynb` | both models × 640, 800, 960 on fold 1 (6 runs) |

Do this for each notebook:
1. Check that your weekly Kaggle GPU quota has at least 15 hours left for both (8 for one).
2. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook* → upload the notebook.
3. *Add Input* → `nithoukhan2/hbfmid` and `nithoukhan/fracatlasfigshare`. No weights dataset is needed.
4. *Settings* → Accelerator **GPU T4 x1** → Internet **On**.
5. Do not edit any cell. *Save Version* → **Save & Run All (Commit)**.
6. The first minutes check the data and run the unit tests. If it stops there, send me the last red error lines.
7. When it finishes, open *Output* and download the 6 `…_report.zip` files into `multi-modal\results\`:
   * `B2_yolo11n_flat_s0_t0_report.zip`, `B2_yolo11n_flat_img800_s0_t0_report.zip`, `B2_yolo11n_flat_img960_s0_t0_report.zip`
   * `ECR_M_ecr_frac_s0_t0_report.zip`, `ECR_M_ecr_frac_img800_s0_t0_report.zip`, `ECR_M_ecr_frac_img960_s0_t0_report.zip`
   * Notebook B gives the same six names with `_t1`.
8. If the last cell says "NOT RUN because of the time limit", send what finished; I will prepare a small notebook for
   the rest.
9. Tell me when the files are there.

## 5. What you get for the paper
`python scripts/imgsz_table.py` writes to `experiments/results/imgsz_study/` (local results folder, not in git):
* `table.tex` (LaTeX, ready for the manuscript), `table.md` and `table.csv`: per model and size, mAP50, mAP50-95,
  fracture-class mAP50-95, AP50 for fractures with a side below and above 96 pixels, GFLOPs, inference time and training time;
* `runs.csv`: every run, for a figure or the supplement.
It also prints the verdict of the rule above.

These tables use the tuning folds. The other tables of the paper use the official split, so the two must not be placed
side by side without saying so. For a paper table on the official split, 800 and 960 also need official-split runs
(640 exists with 5 seeds for both models): 2 models × 2 sizes × 3 seeds = 12 runs, about 21 GPU-hours. To be decided
after this screen.
