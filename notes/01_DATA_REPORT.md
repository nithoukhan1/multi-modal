# 01 — HBFMID "Bone Fractures Detection" Data Report

**Date:** 2026-11-28 · **Phase:** 1 (Data understanding) · **Status:** Complete, awaiting review
**Data examined:** `E:\PhD\Admitted\Research\Project 3\HBFMID\Bone Fractures Detection` (local copy of the Mendeley release, DOI 10.17632/xwfs6xbk47.1)
**Kaggle path (same files):** `/kaggle/input/datasets/nithoukhan2/hbfmid/Human Bone Fractures Multi-modal Image Dataset (HBFMID)/Bone Fractures Detection`
**Reproduce:** `python scripts/data_audit.py --root "<path>" --out reports/data_audit`
**Raw outputs:** `reports/data_audit/` (summary.json, class_distribution.csv, image_manifest.csv, boxes.csv, figures)

No file in the dataset was modified. No model was trained.

---

## Step 1 — Structure and format

```
Bone Fractures Detection/
  data.yaml               nc: 10, paths ../train/images, ../valid/images, ../test/images
  README.roboflow.txt     Roboflow export "Bon Fracture Detection v2", 2023-10-07
  train/images, train/labels   1,347 images / 1,347 label files
  valid/images, valid/labels     128 / 128
  test/images,  test/labels       64 /  64
```

* **Annotation format:** YOLO (Ultralytics) text, one line per box: `class x_center y_center width height`, normalized to [0, 1].
* **Image format:** all 1,539 are 640×640 JPEG, stored as RGB (Roboflow "stretch" resize, so original aspect ratios are lost).
* **Integrity:** 0 missing labels, 0 orphan labels, 0 malformed lines, 0 out-of-range coordinates, 0 boxes outside the frame.
* **Empty label files:** 3 (all in train, all from the source file `114_jpg`). They act as background-only images; whether that is intended is unknown.

**Class IDs (from data.yaml):**

| ID | Class | ID | Class |
|---:|---|---:|---|
| 0 | Comminuted | 5 | Oblique |
| 1 | Greenstick | 6 | Segmental |
| 2 | Healthy | 7 | Spiral |
| 3 | Linear | 8 | Transverse Displaced |
| 4 | Oblique Displaced | 9 | Transverse |

## Step 2 — How the release was built (from README.roboflow.txt + the paper)

1. 641 original images were collected (510 X-ray from public databases, 131 MRI "from the web").
2. Pre-processing in Roboflow: auto-orient, resize to 640×640 (stretch), contrast adjustment.
3. Split 449 / 128 / 64 (train / valid / test), then **only the training set** was augmented ×3 (flip H/V 50%, rotation ±5°, shear ±2°, brightness ±10%), giving 1,347 training images.

Consequence: every training image has two siblings that are lightly transformed copies of the same source. We therefore keep the official publisher split.

## Step 3 — Counts per class and split (boxes; images in brackets)

| Class | Train | Valid | Test | Total | Share |
|---|---:|---:|---:|---:|---:|
| Comminuted | 168 (156) | 15 (15) | 9 (9) | 192 | 10.8% |
| Greenstick | 81 (81) | 10 (10) | 1 (1) | 92 | 5.2% |
| Healthy | 54 (54) | 7 (7) | 3 (3) | 64 | 3.6% |
| Linear | 21 (21) | 1 (1) | **0** | 22 | 1.2% |
| Oblique Displaced | 342 (336) | 30 (30) | 17 (16) | 389 | 22.0% |
| Oblique | 48 (48) | 7 (7) | 2 (2) | 57 | 3.2% |
| Segmental | 18 (18) | 3 (3) | **0** | 21 | 1.2% |
| Spiral | 66 (66) | 5 (5) | 3 (3) | 74 | 4.2% |
| Transverse Displaced | 630 (564) | 65 (53) | 23 (22) | 718 | 40.5% |
| Transverse | 120 (105) | 14 (11) | 8 (8) | 142 | 8.0% |
| **All** | **1,548** | **157** | **66** | **1,771** | |

Figure: `reports/data_audit/fig_class_distribution.png`

**What this means**

* **Severe long tail.** Train imbalance ratio (largest / smallest class) = 630 / 18 = **35 : 1**. The two "displaced" classes are 62.5% of all boxes.
* **The test set cannot measure 2 of 10 classes** (Linear, Segmental: 0 boxes) and has 1 Greenstick box. Test mAP is therefore an average over 8 classes in practice, and three of those classes have ≤3 boxes. One box can move a class AP by up to 100 points. Validation is only marginally better (Linear 1, Segmental 3).
* **Multi-object images:** 220 images have more than one box (max 3); 113 images contain more than one class.

## Step 4 — Box geometry

| Class | Median box area (fraction of image) | Median aspect (w/h) | Small (<32²px) / Medium / Large (≥96²px) |
|---|---:|---:|---|
| Comminuted | 0.026 | 1.23 | 0 / 83 / 109 |
| Greenstick | 0.019 | 1.52 | 0 / 66 / 26 |
| **Healthy** | **0.555** | 0.94 | 0 / 0 / 64 |
| Linear | 0.021 | 0.96 | 0 / 13 / 9 |
| Oblique Displaced | 0.024 | 1.08 | 5 / 172 / 212 |
| Oblique | 0.031 | 1.27 | 0 / 16 / 41 |
| Segmental | 0.026 | 0.87 | 0 / 5 / 16 |
| Spiral | 0.044 | 0.88 | 0 / 21 / 53 |
| Transverse Displaced | 0.015 | 1.46 | 5 / 552 / 161 |
| Transverse | 0.019 | 1.29 | 0 / 82 / 60 |

Figure: `reports/data_audit/fig_box_area.png`

* Fracture boxes are mostly **medium-sized** at 640 px (median side ≈ 88 px; only 10 of 1,707 fracture boxes are "small" by COCO rules). So small-object tricks (P2 heads, etc.) are not well motivated by this dataset.
* **"Healthy" is a different kind of object.** Its boxes cover ~55% of the image (a whole bone/region), while fracture boxes cover 1.5–4%. A detector must learn two incompatible localisation tasks under one head. This is a label-semantics issue worth stating in any paper, and it also explains why Healthy usually reaches ~99% AP (large, easy box).

## Step 5 — Modality (X-ray vs MRI)

There is **no modality label** in the release. File names give a partial hint: 202 images contain `mri` in the name (174 train / 18 valid / 10 test), 3 contain `xr`, and 1,334 are unmarked. Unmarked images are visually mostly radiographs. 1,473 of 1,539 images are effectively grayscale.

**Important finding: class and modality are confounded.** In the 202 MRI-named images:

| Class | Boxes in MRI-named images | Share of that class |
|---|---:|---:|
| Comminuted | 105 / 192 | **55%** |
| Transverse Displaced | 73 / 718 | 10% |
| Oblique Displaced | 28 / 389 | 7% |
| Greenstick | 6 / 92 | 7% |
| Linear | 3 / 22 | 14% |
| Healthy, Spiral, Segmental, Oblique, Transverse | 0 | 0% |

So a detector can partly predict "Comminuted" from "this looks like an MRI" (a shortcut). This also means **HBFMID is not paired multi-modal data**: images of different modalities are of different patients/bones. "Multi-modal" here means "mixed-modality pool".

Other provenance clues: many MRI names look like `14_mri_0_1114_jpeg`, the naming pattern of offline augmentation tools (e.g., Keras `ImageDataGenerator`), suggesting some MRI source images were themselves produced by augmentation before Roboflow.

## Step 6 — Integrity of the image files

**Exact duplicates:** none (all SHA-256 hashes unique).

**Augmentation families in training.** Roboflow names files `<source-name>.rf.<hash>.jpg`. Training source names appear 3, 6, 9, 12, 15 or 18 times, i.e. multiples of the x3 augmentation. There are 245 unique source names but 641 source images, so different images can share generic names such as `13_jpg`; file names must not be used as image identifiers.

**Policy:** we use the **official publisher split unchanged**, as the authors and all published HBFMID papers do.

## Step 6b — External generalization set: FracAtlas

FracAtlas (Abedeen et al., *Scientific Data* 2023) is already in the project folder: 4,083 musculoskeletal radiographs, 717 fractured with YOLO boxes (single "fracture" class), 3,366 non-fractured. It will be used **only for testing** generalization of HBFMID-trained models (never for training). Because it has one class, the test is class-agnostic: fracture localisation AP50 and false positives per normal image.

## Step 7 — Checks against the base paper

| Paper statement | What the release shows |
|---|---|
| 641 images: 510 X-ray, 131 MRI | Cannot verify; only 202 file names say MRI. |
| Split 449/128/64, train ×3 → 1,347 | Counts match (1,347/128/64). |
| Table 1: 50 healthy originals → 150 training images | Only **54** training images have a Healthy box. Unclear where the remaining ~96 "healthy" images went (possibly labelled with other classes or the table is approximate). |
| Table 1: MRI training originals = 50 (×3 = 150) | 174 training images have MRI names. |
| Table 5 reported as model results | Table 5 is explicitly *validation* results; the paper reports no separate test-set table. |
| "average mAP50 score is 0.48" (Sec. 5.5) | That number is mAP50-95 (Table 4/5); likely a typo. |

## Step 8 — Implications for method design (input to idea generation)

| Data fact | Design implication |
|---|---|
| 35:1 long tail; Linear 22, Segmental 21 boxes total | Methods that **share statistical strength** between classes (attribute/hierarchy sharing, balanced losses) are better motivated than generic attention blocks. |
| Class names are compositions (pattern × displacement), and follow clinical AO/OTA morphology (simple: spiral/oblique/transverse; multifragmentary: segmental/comminuted) | A **factorized, morphology-aware classification head** is directly motivated by the label space. |
| Healthy boxes are 20–40× larger than fracture boxes | Treat "fracture vs no fracture" and "which subtype" as separate factors; report fracture-only macro AP. |
| Modality–class confound (55% of Comminuted in MRI images) | Report modality-stratified results; consider a modality-debiasing component. |
| Test lacks Linear/Segmental; ≤3 boxes for 3 classes | Primary decisions on **validation + multi-seed**; report per-class support; avoid claims about absent classes. |
| All published results are within-dataset only | Add **FracAtlas** as an external generalization test. |
| Mostly medium-size boxes | Small-object modules are not a priority. |

## Open points for the person

1. Do we use the empty-label `114_jpg` images as background images (default in Ultralytics) — recommended: yes, unchanged.
2. FracAtlas as external, class-agnostic generalization test: **approved 2026-11-28**.
