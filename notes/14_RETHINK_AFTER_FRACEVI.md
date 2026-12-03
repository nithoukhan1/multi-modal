# 14 — Rethink after FracEvi-YOLO (Fracture Evidence-aware YOLO): diagnostic and first literature check for R2

Date: 2026-12-03. Context: `experiments/S10_FRACEVI_BATCH2_VERDICT.md` (FracEvi-YOLO stopped).

## 1. Diagnostic: where YOLO11n loses its score (validation, YOLO11n from scratch, seed 1)

AP at each IoU (box-overlap) threshold, mean over the 10 classes:

| IoU | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| mean AP | 0.918 | 0.902 | 0.863 | 0.807 | 0.737 | **0.464** | 0.284 | 0.178 | 0.075 | 0.000 |

* mAP50-95 (0.523) is the mean of this row; 0.70 → 0.80 loses 0.45 AP. The detector finds fractures;
  its box edges agree with the annotation only to about IoU 0.7.
* Per class the cliff is abrupt for classes with very few validation boxes (Linear: 1.00 up to IoU 0.70, then 0.00),
  so class-level mAP50-95 is very noisy on the 128-image validation split.
* Pooled fracture classes: AP50 0.896, AP50-95 0.409.

Hypothesis: fracture box extents are ambiguous (where a fracture line "ends" is a judgement), so annotated edges are
noisy. A regressor trained to hit one exact edge learns a blurred average; methods that add context or recall
(every module we tried) loosen boxes further.

## 2. R2 — boundary-uncertainty-aware box regression: first literature check (not yet exhaustive)

| Work | What it does | Relation to R2 |
|---|---|---|
| KL-Loss (He et al., CVPR 2019) and Gaussian YOLOv3 (2019) | Predict a variance per box edge; down-weight uncertain edges | General detection; not fracture-specific; no YOLO11 DFL version |
| Generalized Focal Loss / DFL (Li et al., NeurIPS 2020) | Box edge as a discrete distribution; YOLO11 already uses it | R2 must go beyond plain DFL |
| [OA-MIL, Robust Object Detection with Inaccurate Bounding Boxes (Liu et al., ECCV 2022)](https://arxiv.org/abs/2207.09697), [code](https://github.com/cxliu0/OA-MIL) | Treats each noisy box as a bag of candidate boxes; selects/extends accurate instances | Strongest general prior work on noisy boxes; two-stage (Faster R-CNN) setting |
| [Spatial Self-Distillation for detection with inaccurate boxes (arXiv 2307.12101)](https://arxiv.org/pdf/2307.12101) | Self-distillation refines noisy boxes during training | Same problem, general images |
| [FMG-Det (arXiv 2505.23726)](https://arxiv.org/html/2505.23726) | Foundation models correct noisy boxes; cites that box noise hurts more than class noise | Supports the hypothesis; heavy foundation model |
| [Data-centric survey of annotation errors in detection (Springer AIR 2026)](https://link.springer.com/content/pdf/10.1007/s10462-026-11502-z.pdf) | Catalogues misaligned/duplicate box errors | Background |
| Fracture detection papers ([BF-YOLOv11n Focal-SIoU, Sensors 2025](https://doi.org/10.3390/s25185793); [WCAY, Sci Rep 2024](https://www.nature.com/articles/s41598-024-77878-6)) | Change the IoU loss; WCAY notes attention spreading beyond the labelled box | No fracture paper found that models box-edge ambiguity explicitly |

First reading: the noisy-box problem is studied for general images (mostly two-stage detectors); **no fracture-detection
paper found that models box-edge ambiguity**, and no one-stage YOLO11/DFL formulation of it on HBFMID. The novelty
would sit in (a) the fracture-specific measured motivation (the IoU-profile diagnostic above), and (b) a light
one-stage formulation inside YOLO11's distribution head. Full-text check of KL-Loss, OA-MIL and Spatial
Self-Distillation needed before design.

## 3. Status

Waiting for the project owner's choice among R1 / R2 / R3 (`S10` §4). Recommendation: R2 main, R1 cheap side check.
