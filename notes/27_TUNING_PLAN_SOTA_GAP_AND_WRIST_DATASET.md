# 27 — Tuning status and plan, gap to SOTA, top-journal papers, wrist dataset (2026-12-12)

## 1. Was anything tuned? No
All 135 recorded runs used the same settings: image size 640, batch 16, SGD, learning rate 0.01 falling linearly to 1 %,
momentum 0.937, weight decay 0.0005, mosaic 1.0 (off for the last 10 epochs), horizontal flip 0.5, HSV
0.015/0.7/0.4, translate 0.1, scale 0.5; no rotation, vertical flip, mixup, copy-paste or multi-scale.
Only the epoch count changed (200 from COCO weights, 300 from scratch, 80 for fracture-prior pretraining).
The method weights (lambda_loc 1.0, lambda_sub 0.25, gamma 1.0, degradation weight 0.5) were also fixed in advance.

What the existing curves already say:

| Model | Epoch of best mAP50-95 (per seed) | Best mAP50-95 | Mean of last 20 epochs |
|---|---|---|---|
| YOLO11n, COCO start, 200 epochs | 80–107 | 50.5 | 46.9 |
| ECR-Frac, COCO start, 200 epochs | 53–126 | 51.6 | 47.4 |
| YOLO11n, from scratch, 300 epochs | 160–234 | 50.9 | 48.2 |

Longer training is therefore not a promising direction. Image size, optimizer and augmentation are untested.

Notes: HBFMID images are 640 × 640 at source, so 800 or 960 adds no image detail; it only gives small fractures more
cells in the feature maps. HBFMID labels are boxes without outlines, so the Ultralytics `copy_paste` setting does
nothing on this dataset; a box-level version would have to be written.

## 2. Tuning plan (proposed, not started)
Rules: YOLO11n and ECR-Frac get the same list of settings and the same number of runs, and each may keep its own best
setting. Settings are chosen on held-out folds of the **training** images, grouped by original image, by mAP50-95. The
official validation split is used only for the final 5-seed confirmation, the test split once at the end.

| Step | Settings | Runs | GPU-hours (Kaggle T4) |
|---|---|---|---|
| 1 Image size | 640, 800, 960 | 3 × 2 models × 2 folds = 12 | about 14 |
| 2 Optimizer and length | SGD 0.002; AdamW 0.000667 (base article); SGD 0.01 with 100 epochs | 12 | 7 at 640, 12 at 800, 17 at 960 |
| 3 Augmentation | mosaic off; mosaic off for the last 50 epochs; rotation ±10°; box-level copy-paste | 16 | 12 / 19 / 27 |
| 4 Confirmation | best setting of each model, official split, 5 seeds | 10 | 9 / 15 / 21 |
| 5 SOTA row | LiteFracNet re-implementation at the chosen image size, 3 seeds | 3 | 8 / 12 / 17 |

Total: about 50 GPU-hours if 640 stays best, 71 at 800, 95 at 960.
Gate after step 1: a larger size is adopted only if it gains at least 1.0 mAP50-95 for at least one of the two models
on the mean of both folds; otherwise 640 stays.
Expectation: tuning will probably lift the baseline too. What matters for the paper is the paired difference after tuning.

## 3. Gap to SOTA (official split, mean of 5 seeds; checkpoint chosen by mAP50-95)

| Model | mAP50 | To LiteFracNet published (93.46) | mAP50-95 | To best published on this split (YOLOv9t 51.1, 1 run) |
|---|---|---|---|---|
| ECR-D (ECR-Frac + degradation predictor) | 92.23 | −1.23 | 51.38 | +0.3 |
| ECR-B04 (degradation predictor) | 92.16 | −1.30 | 51.66 | +0.6 |
| ECR-Frac (region/context consistency) | 91.89 | −1.57 | 51.61 | +0.5 |
| ECR-Frac + fracture prior | 91.61 | −1.85 | 50.82 | −0.3 |
| YOLO11n | 90.74 | −2.72 | 50.40 | −0.7 |
| LiteFracNet, our re-implementation (from scratch, 3 seeds) | 89.44 | −4.02 | 50.44 | −0.7 |

Both from scratch: ECR-Frac 90.18 / 49.39 against LiteFracNet 89.44 / 50.44, so ahead in mAP50 and behind in mAP50-95.
The earlier wording "beats LiteFracNet under the same protocol" mixed starting weights; S22 is read with this correction.

Effect of the checkpoint rule: highest mAP50 reached at any epoch (training curves, mean over seeds): ECR-Frac 93.72,
ECR-D 93.58, YOLO11n 93.06, ECR-B04 93.00, LiteFracNet re-implementation 91.00. mAP50-95 at those epochs is only about
47–49. This number picks the best epoch on the images it is reported on, lifts the baseline as well, and must not be
set against 93.46, because the LiteFracNet paper does not state its checkpoint rule.

## 4. Why some papers report more
| Paper | Reported | Difference from our protocol |
|---|---|---|
| YOLOv11 comparison (CNAHPC 2025) | 99.49 mAP50 / 84.13 | abstract only: own "manual augmentation and annotation process", so labels and image set differ; PDF locked, split unverified |
| YOLOv11 + k-fold (RAAICON 2025) | 97.2 mAP50 | k-fold, not the official split; grouping not verified (abstract only) |
| FDEA-Net (Mathematics 2026) | 97.5 / 66.4 | trained on 6,412 other X-rays, tested on the X-ray subset only; its YOLO11 baseline already scores 95.8 / 61.4 there (to be re-checked in the PDF) |
| APSURS 2026 | 96.98 / 59.77 | own 80/10/10 re-split, separate models per modality |
| Hierarchical YOLOv9 (ICDSBS 2025) | 93.5 mAP50 | extra X-rays added |
| LiteFracNet (Applied Sciences 2026) | 93.46 mAP50 | official split, 5 runs; about 24 module alternatives compared by single runs; validation or test not stated |
| Classification papers | 96–99 % accuracy | different task and metric |

## 5. Papers on HBFMID in SCI Q1/Q2 journals (quartiles to be confirmed in JCR)
Detection: base article (Applied Intelligence 2024), LiteFracNet (Applied Sciences 2026), FDEA-Net (Mathematics 2026).
Classification: 22-class EfficientNet-B3 (Diagnostics 2026), AFS-HERMS (Journal of Imaging Informatics in Medicine 2026),
calibrated framework (Intelligence-Based Medicine 2026, quartile unconfirmed).
OpenAlex lists 41 papers citing the base article. Scientific Reports 2025 (YOLOv10 tuning) uses a Roboflow dataset and
Frontiers in Digital Health 2026 uses FracAtlas, so neither belongs to this list.

## 6. Wrist-Fracture-Images (github.com/djoshi712/Wrist-Fracture-Images)
* Wrist X-rays, 416 × 416 JPG, 2 MB in total. 117 image files but 90 different images: the 90 in `train/` include the
  same 27 that are in `valid/` and `test/`. The annotation files list 63 / 18 / 9 images.
* 93 boxes on 45 images: Radius 66, Ulna 24, Scaphoid 3. The other 45 images have no box; the README does not say if
  they are normal. Boxes are small: median 0.54 % of the image.
* Labels name the broken bone, not the fracture type, so only one class "fracture" is comparable with ours.
* No licence file. The README allows research access on condition of citing Joshi et al., Neural Computing and
  Applications 34:19061–19077 (2022). That paper used 315 images; the repository holds only 90 of them.
* Overlap with GRAZPEDWRI-DX: none expected (exported March 2021 with its own file names and annotations, GRAZPEDWRI-DX
  was published in 2022 from Graz), not checked image by image. Patient age is not stated.
* Use: small second external test set (one class, bootstrap confidence interval). Too small for pretraining, where
  GRAZPEDWRI-DX has about 20,000 images. Models with the fracture prior were pretrained on wrist X-rays, so their
  wrist result must be reported with that advantage stated.
