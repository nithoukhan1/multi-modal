# S23 — Image-size study: YOLO11n and ECR-Frac at 640, 800 and 960

Date: 2026-12-13. Plan and rule: `notes/28_IMAGE_SIZE_STUDY_PLAN_AND_GUIDE.md`. Commit of the runs: a43f95e.

## 1. Runs
12 of 12 runs complete and verified: Tesla T4, Ultralytics 8.4.220, 200 epochs, seed 0, batch 16 actually used in every
run, no memory error, held-out images only from the official training set. Score tables are in the local results folder
(`experiments/results/imgsz_study/`, not in git) because they are on tuning folds, not on the official split.

## 2. Pre-set rule (a larger size needs at least +1.0 mAP50-95 over 640 on the mean of both folds)

| Model | Outcome | Size by the rule |
|---|---|---|
| ECR-Frac (region/context consistency) | 960 passes, positive on both folds | **960** |
| YOLO11n (baseline) | 960 narrowly misses the threshold; the two folds disagree in sign | **640** |

800 is not the best size for either model.

## 3. How strong is this evidence? Weak
* The gain of a larger size differs between the two folds by more than the threshold itself for YOLO11n, so one
  seed on two folds cannot settle the question. Values are in the local results folder.
* At 960, ECR-Frac is ahead of YOLO11n on one fold and behind by a similar amount on the other.
* The expected reason for a gain was not seen: AP50 on the smaller fractures (side below 96 pixels) did not improve at
  960 for either model and fell for ECR-Frac.
* Cost at 960: 15.0 instead of 6.6 GFLOPs, inference 11 instead of 5 ms per image on a T4, training time doubled.

So 960 is a candidate, not a result. As fixed in notes/28, it must be confirmed on the official split.

## 4. Decision
1. **The main comparison table stays at 640 for every model.** HBFMID is published at 640, and the base article and
   LiteFracNet use 640. This replaces the advice in notes/29 to hold the baselines: their 640 runs are needed whatever
   happens at 960.
2. **960 is confirmed for both models, not only for ECR-Frac.** ECR-Frac at 960 against YOLO11n at 640 would mix the
   method with a 2.3 times larger computation.
3. The 640 and 960 official-split results also give the article its image-size study, on the same images as its other
   tables.

## 5. Confirmation runs and rules (fixed before any result)
`notebooks/conf960_A_ecr_frac.ipynb` (ECR-Frac, seeds 0–2) and `notebooks/conf960_B_yolo11n.ipynb` (YOLO11n, seeds 0–2):
official split, trained and tested at 960, paired with the finished 640 runs of the same seeds.

* **After 3 seeds:** seeds 3 and 4 are run only if ECR-Frac at 960 gains at least +0.5 mAP50-95 over ECR-Frac at 640 on
  average and its mean mAP50 is not lower.
* **After 5 seeds:** 960 becomes the headline setting only if the mean gain is at least +1.0 mAP50-95, positive in at
  least 4 of 5 seeds, and ECR-Frac at 960 is above YOLO11n at 960 in both mAP50 and mAP50-95.
* Otherwise the headline stays at 640, and 960 is reported in the image-size table as it is.

Robustness and FracAtlas are now evaluated at the training size of each model (`--imgsz`). At 640 the scores are
unchanged (checked by re-running YOLO11n seed 0: identical).

## 6. Order of runs

| Order | Notebook | GPU-hours |
|---|---|---|
| 1 | `conf960_A_ecr_frac` (ECR-Frac at 960, 3 seeds) | about 8.5 |
| 1 | `conf960_B_yolo11n` (YOLO11n at 960, 3 seeds) | about 4.5 |
| 2 | `base_A_yolov8n_yolov10n` (YOLOv8n and YOLOv10n at 640, 5 seeds each) | about 7 |
| 2 | `base_B_yolo12n` (YOLO12n at 640, 5 seeds) | about 5 |
| 3 | `base_C_rtdetr_s01`, `base_D_rtdetr_s2` (RT-DETR-L at 640, 3 seeds) | about 12 to 20 |

Kaggle steps are the same as before (notes/29, section 4).
