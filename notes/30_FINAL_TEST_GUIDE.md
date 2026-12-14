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

## 3. Kaggle steps
1. **Create a small private dataset** with the five older weight files: *Create* → *New Dataset* → upload
   `multi-modal\results\final_test_old_weights.zip` → name it `hbfmid-final-test-old-weights` → keep it **Private**.
2. **Import** `notebooks/final_test.ipynb` (*Create* → *New Notebook* → *File* → *Import Notebook*).
3. ***Add Input*** → `nithoukhan2/hbfmid` and the new dataset `hbfmid-final-test-old-weights`.
4. ***Add Input*** → filter *Your Work* → *Notebooks* → add the Output of these 10 notebooks (names as you imported them):

| Notebook | Weights it holds |
|---|---|
| `stage1_A_litefracnet` | LiteFracNet, seeds 0–2 |
| `stage1_B_ecr_confirm` | ECR-Frac and YOLO11n, seeds 3–4 |
| `stage2c_B_fprior_official` | fracture prior, plain training |
| `stage2c_C_combined_official` | full model |
| `base_A_yolov8n_yolov10n` | YOLOv8n, YOLOv10n |
| `base_B_yolo12n` | YOLO12n |
| `base_C_rtdetr_s01`, `base_D_rtdetr_s2` | RT-DETR-L |
| `control_fprior_corruptaug` | fracture prior + corruption augmentation |
| `ablation_fprior_uniform` | fracture prior + uniform consistency |

5. *Settings* → **GPU T4**, Internet **On**. Run only the first two code cells. The second prints how many of the 51 files
   were found. "Missing: ['ECR_M_ecr_frac_s0']" is fine: that one is retrained automatically with the same seed.
6. If any other file is listed, the cell stops. Attach the missing notebook and run the cell again.
7. Then *Save Version* → **Save & Run All**. About 2 to 3 GPU-hours.
8. Download `final_test_report.zip` into `multi-modal\results\` and tell me.
