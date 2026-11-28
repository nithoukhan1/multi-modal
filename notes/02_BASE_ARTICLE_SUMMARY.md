# 02 — Base Article Summary and Critical Review

**Article:** Parvin, S., & Rahman, A. (2024). *A real-time human bone fracture detection and classification from multi-modal images using deep learning technique.* Applied Intelligence, 54(19), 9269–9285. https://doi.org/10.1007/s10489-024-05588-7
**Local PDF:** `..\Parvin and Rahman - 2024 - ....pdf` (read in full, 17 pages)
**Role in our project:** dataset paper and original benchmark (HBFMID). Not a strong methods paper; the contribution is mainly the dataset.

---

## Step 1 — Problem and motivation

Manual reading of fracture images is slow and error-prone; the authors want a real-time system that both **localises** a fracture and **classifies** its type from mixed X-ray and MRI images. Small datasets lead to over-fitting, so they rely on augmentation.

## Step 2 — Dataset (HBFMID)

* 641 images (510 X-ray from public databases, 131 MRI from the web); body regions: elbow, finger, forearm, humerus, shoulder, wrist, femur, shinbone (X-ray); spinal cord, knee, ankle, hip (MRI); plus healthy bone.
* 10 classes: Comminuted, Greenstick, Healthy, Linear, Oblique, Oblique Displaced, Segmental, Spiral, Transverse, Transverse Displaced.
* Roboflow pipeline: annotate → auto-orient, resize 640×640, contrast adjust → split 449/128/64 → augment training ×3 (flip H/V, rotation ±5°, shear ±2°, saturation ±5%, brightness ±10%, zoom 2%) → 1,347/128/64 = 1,539 images.
* Table 1 gives per-region original/augmented counts for the training set only.

## Step 3 — Method

* Plain **YOLOv8m** (Ultralytics 8.0.189, 25.9 M parameters, 78.7 GFLOPs), pretrained `yolov8m.pt` weights.
* Loss: standard YOLOv8 = BCE (class) + CIoU + DFL (box). Equations 1–4 restate the standard losses.
* No architectural change. The "proposed method" is the pipeline (data collection → Roboflow → YOLOv8).

## Step 4 — Training setup

| Setting | Value |
|---|---|
| Hardware | Google Colab, Tesla T4 |
| Software | Python 3.10.12, PyTorch 2.0.1, Ultralytics 8.0.189 |
| Optimizer | AdamW, lr0 0.000667, weight decay 0.0005, momentum 0.9, lrf 0.1 (cosine) |
| Input / batch | 640 / 16 |
| Epochs | 50, 100, 200 (three experiments) |

## Step 5 — Results reported

**Table 4 (overall, by epochs):**

| Epochs | P | R | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 50 | 0.89 | 0.84 | 0.89 | 0.46 |
| 100 | 0.92 | 0.90 | 0.90 | **0.49** |
| 200 | **0.95** | **0.93** | **0.92** | 0.48 |

**Table 5 (per class, validation set, 200 epochs), mAP50 / mAP50-95:** Comminuted 0.82/0.39, Greenstick **0.68**/0.31, Healthy 0.99/0.70, Linear 0.99/0.39, Oblique Displaced 0.96/0.40, Oblique 0.89/0.48, Segmental 0.99/0.83, Spiral 0.99/0.47, Transverse Displaced **0.86**/0.33, Transverse 0.98/0.48.

**Table 6 (comparison, same data):** Faster R-CNN 80.8, YOLOv5 88.9, YOLOX 90.2, YOLOv7 90.7, YOLOv8 91.6 mAP; YOLOv8 78.7 GFLOPs, 49.7 MB. Inference ≈ 4 ms/image.

**Confusion matrix (Fig. 7):** main errors in Comminuted, Greenstick, Oblique Displaced, Transverse Displaced; 17% of Transverse Displaced missed as background. Best F1 0.89 at confidence 0.562.

## Step 6 — Critical review (limitations we can build on)

| # | Limitation | Why it matters for us |
|---|---|---|
| L1 | **No methodological novelty** — off-the-shelf YOLOv8m. | Room for a method contribution; the dataset paper sets a low bar but later papers (LiteFracNet 93.5%) raised it. |
| L2 | **Per-class results are on the validation set**; no clearly separated test-set table. The "best" model was selected and reported on the same data. | We must keep validation for selection and report test separately, with multiple seeds. |
| L3 | **No external evaluation.** All results are on HBFMID itself. | Add a generalization test on an independent dataset (FracAtlas). |
| L4 | **"Multi-modal" is a mixed pool**, not paired modalities; no modality labels released; no per-modality results. | Avoid "fusion" claims. Modality–class confound (Comminuted mostly MRI) is unexamined. |
| L5 | **Class imbalance acknowledged but not handled** (Sec. 4.5 says poor minority performance "was expected"). | Long-tail handling is a legitimate gap. |
| L6 | **Weakest classes are the clinically subtle ones:** Greenstick (0.68), Comminuted (0.82), Transverse Displaced (0.86). | A method should target fine-grained subtype discrimination, not just localisation. |
| L7 | **Label structure ignored.** Classes are compositions (pattern + displacement) and map onto AO/OTA morphology, but are treated as 10 independent labels. | Motivates a structure-aware (factorized) classifier. |
| L8 | **Healthy as a detected box** covering ~55% of the image mixes two tasks. | Separate "fracture present" from "which subtype"; report fracture-only macro AP. |
| L9 | Metric errors: Eq. (5) defines AP as a precision ratio; Sec. 5.5 calls 0.48 "mAP50" (it is mAP50-95); Table 7 compares precision across different datasets. | Use standard COCO/Ultralytics definitions; do not compare across datasets. |
| L10 | Single run, no variance, no statistical test; no code release. | Use ≥3 seeds and report mean ± SD; release code. |
| L11 | Table 1 says 150 healthy training images, but only 54 training images carry a Healthy box. | Report as an inconsistency; do not rely on Table 1 counts. |

## Step 7 — What we take from it

1. **Benchmark protocol to stay comparable:** publisher split, 640 px, 10 classes, mAP50 and mAP50-95, P/R.
2. **Baseline numbers to cite (not to beat blindly):** YOLOv8m 92% mAP50 (validation); later LiteFracNet 93.5% (Applied Sciences 2026).
3. **Gaps to target:** fine-grained subtype errors, long tail, label structure, mixed-modality confound, and lack of an external generalization test.
