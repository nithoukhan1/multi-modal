# Experimental Protocol (Phase 3) — DRAFT for your approval (Gate G3)

**Date:** 2026-11-28 · **Code:** `src/mf_yolo/` · **Configs:** `configs/*.yaml` · **Registry:** `experiments/REGISTRY.csv`
After approval, any change is logged in `docs/DECISION_LOG.md` as a deviation, and affected runs are repeated.

## 1. Data
* HBFMID official split, unchanged: train 1,347 / valid 128 / test 64 images; 10 classes (`data.yaml` order).
* Notebook stops if counts differ. Dataset files are never modified (runtime YAML points to the Kaggle input).
* FracAtlas (`/kaggle/input/datasets/nithoukhan/fracatlasfigshare`): **test-only**, class-agnostic, never used for training or tuning.

## 2. Software and hardware
* Ultralytics **8.4.220** (pinned), PyTorch = Kaggle default (recorded in each receipt), single GPU (T4 or P100, recorded).
* Code version = git commit recorded in every receipt.

## 3. Training (identical for every model)
| Setting | Value |
|---|---|
| Initialisation | COCO-pretrained weights of the named detector (`yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt`); new head layers randomly initialised with prior-matched biases |
| Image size / batch | 640 / 16 |
| Epochs | 200, **no early stopping** (`patience: 0`) |
| Optimiser | SGD, lr0 0.01, lrf 0.01, momentum 0.937, weight decay 0.0005, warm-up 3 epochs |
| Augmentation | Ultralytics defaults (mosaic, HSV, flips, scale/translate), mosaic off for last 10 epochs |
| Mixed precision | AMP on |
| Image cache | RAM (speed; small non-determinism accepted — repeatability is handled by seeds) |
| Seeds | 0, 1, 2 (ablations/sensitivity: 0, 1; a third seed if the difference to M1 is within 1 SD) |

**MF hyper-parameters, fixed in advance (no tuning, to avoid test-set or validation over-fitting):** τ = 1.0 (logit adjustment; the theoretically motivated value in Menon et al. 2021), λ_a = 0.5 (same weight as the YOLO classification gain). Optional sensitivity runs τ ∈ {0.5, 1.5} only if quota remains; reported as such.

## 4. Model selection and test policy
* Checkpoint = Ultralytics `best.pt` (best validation fitness), same rule for every model.
* The 64-image test set is evaluated **once**, after all runs are frozen (stage S8). No decision uses test results.

## 5. Metrics
| Role | Metric |
|---|---|
| **Primary** | Fracture-only macro mAP50-95 on validation (mean of the 9 fracture-class APs; Healthy excluded) |
| Secondary | mAP50, mAP50-95 (10 classes), precision, recall; group-level AP (simple / multifragmentary / incomplete); within-pair accuracy (T vs TD, O vs OD) among correctly localised boxes; per-class AP with box counts |
| Generalization | FracAtlas class-agnostic AP50 (717 fractured images); false positives per normal image (3,366 images) at the confidence threshold that maximises F1 on HBFMID validation |
| Cost | parameters, GFLOPs, T4 batch-1 latency (median of 200 runs after 50 warm-up) |

### 5a. How the extra metrics are computed (`src/mf_yolo/evaluate.py`, same for every model)
* Predictions from `best.pt` at conf 0.001, NMS IoU 0.7, max 300 boxes; greedy matching as in Ultralytics' validator; AP via Ultralytics `ap_per_class`. (Standard mAP from this script differs from Ultralytics' `val()` by < 0.01 because `val()` uses rectangular batches; the paper reports Ultralytics `val()` for standard metrics.)
* **Group AP:** predicted and true classes mapped to simple / multifragmentary / incomplete / healthy, then NMS per group, then AP.
* **Class-agnostic fracture AP:** all 9 fracture classes mapped to "fracture", Healthy dropped.
* **Operating threshold:** confidence that maximises class-agnostic F1 on HBFMID validation; reused unchanged on FracAtlas.
* **Within-pair accuracy:** for T/TD and O/OD ground-truth boxes, among those localised (IoU ≥ 0.5) by a same-pattern prediction above the threshold, the fraction with the correct displacement label.
* **FracAtlas:** images resized to 640×640 by stretching (the same preprocessing the HBFMID authors used); 25 images with an EXIF rotation tag excluded (box orientation ambiguous); ~59 slightly truncated JPEGs read normally. Metrics: class-agnostic AP50 / AP50-95 on fractured images, false positives per normal image, image-level sensitivity and specificity at the operating threshold.

## 6. Statistics
* Report mean ± SD over seeds for every model.
* Paired differences per seed (M1 − comparator) with 95% t-interval; n = 3 is small, so intervals are reported, not only p-values.
* Test set: image-level bootstrap (1,000 resamples) 95% CI for mAP.
* All runs kept, including failures (`REGISTRY.csv`).

## 7. Success criteria (decided before any MF result)
1. **Primary:** M1 > B2 on the primary metric, paired 95% CI above 0.
2. **Mechanism:** M1 > R1 (random grouping) on the primary metric.
3. **Competitive:** M1 ≥ best of L1, L2, L3, H1.
4. **No harm:** M1 overall mAP50 ≥ B2 − 0.5 points.
5. **Generalization:** M1 ≥ B2 on FracAtlas AP50, or fewer false positives per normal image.
6. **Generality:** MF > flat on at least 2 of 3 detectors.
7. **Beyond WordTree:** M1 > W1 (shows the value of displacement factor + logit adjustment + aux loss).

Criteria 1 and 2 are required for the planned paper.

## 7b. Proposed change before approval (from the local sanity check, see `experiments/sanity_local/`)

The local 20-epoch check showed that the 9-class fracture macro mAP50-95 is dominated by Segmental (3 validation boxes) and Linear (1 box). To keep the primary decision stable, **proposed**:
* **Primary:** standard 10-class **mAP50-95** on validation (also the metric every HBFMID paper reports), mean over 3 seeds.
* **Co-primary for the mechanism:** **group-level AP50-95** (simple / multifragmentary / incomplete; 157 validation boxes pooled into 3 well-supported groups).
* Fracture-only macro mAP50-95 moves to secondary and is reported with per-class box counts.
This change is made before any official (Kaggle, 200-epoch) result exists. Your decision.

## 8. Run list
See `experiments/REGISTRY.csv` (stages S1–S8, configs and seeds).
