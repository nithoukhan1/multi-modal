# 30 — Final one-time test-set evaluation: protocol and Kaggle guide

Date: 2026-12-14. Protocol fixed in `experiments/S25_CONTROL_RESULT_AND_METHOD_DECISION.md` section 7, before any test
result. **Opening the test set freezes every model and setting.**

## 1. What is evaluated
51 checkpoints, listed with their recorded validation scores in `experiments/final_test/frozen_models.json`: YOLOv8n,
YOLOv10n, YOLO11n, YOLO12n (5 seeds each), RT-DETR-L (3), LiteFracNet re-implementation (3), ECR-Frac (5), and from the
fracture-prior start: plain, corruption augmentation, uniform consistency, full model (5 each).

The notebook first recomputes the validation score of every checkpoint. If one file is missing or does not match, it stops
and the test images are not read.

## 2. How the results are read (fixed now)
* Main measures: mAP50 and mAP50-95 (clean), mean mAP50-95 on degraded images (types seen and not seen).
* Main comparisons: full model against each of the five standard detectors, against plain corruption augmentation and
  against uniform consistency (both from the fracture prior). Same paired tests as in S24 to S26.
* The split has 64 images and no Linear or Segmental boxes, so differences of a few points can be chance. Confidence
  intervals over images are reported. Results go into the paper whatever they show.

## 3. Kaggle steps (one weights file)
All 51 checkpoints are packed in `multi-modal\results\final_test_weights.zip` (local file, not on GitHub).

1. *Create* → *New Dataset* → upload `final_test_weights.zip` → name it `hbfmid-final-test-weights` → keep it **Private**.
   Wait until Kaggle has finished processing it; it unpacks the zip by itself.
2. *Create* → *New Notebook* → *File* → *Import Notebook* → `notebooks/final_test.ipynb`.
3. *Add Input* → `nithoukhan2/hbfmid` and `hbfmid-final-test-weights`. Nothing else is needed.
4. *Settings* → **GPU T4**, Internet **On**. Do not edit any cell.
5. *Save Version* → **Save & Run All**. The second code cell must print "51 of 51 found"; otherwise the notebook stops.
6. Download `final_test_report.zip` into `multi-modal\results\` and tell me.
