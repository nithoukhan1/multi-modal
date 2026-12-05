# S15 — FracPrior-YOLO (Fracture-Prior YOLO), module M1 (fracture-prior pretraining): first result

Date: 2026-12-06. Commit used on Kaggle: d42f094 (all four runs, Tesla T4, Ultralytics 8.4.220).

## 1. What was run

| Step | Run | What it does |
|---|---|---|
| Pretraining | `PRE_grazpedwri_fracture_yolo11n_s0` | YOLO11n from scratch, one class "fracture", 80 epochs on 19,352 GRAZPEDWRI-DX images (5,814 patients) |
| M1 | `FP_M1_yolo11n_scratch_s0/s1/s2` | HBFMID training identical to the baseline `B2_yolo11n_scratch` (300 epochs, SGD, 640 px) except the starting weights: 493 of 499 tensors copied from the pretraining (all but the class outputs) |

Baseline = the 5 identical YOLO11n runs we already have (`B2_yolo11n_scratch` seeds 0–2 and the control `EDGE_none_yolo11n_scratch` seeds 0–1). Paired comparison = same seed of `B2_yolo11n_scratch`.

## 2. Pretraining worked

On the 974 held-out GRAZPEDWRI-DX images (277 patients not used in training): fracture **mAP50 91.4, mAP50-95 53.3**, precision 91.7, recall 82.5. Time 3.9 h (177 s per epoch).

## 3. HBFMID official validation split (128 images, 157 boxes)

| Run | Seed | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| Baseline YOLO11n (`B2_yolo11n_scratch`) | 0 / 1 / 2 | 89.9 / 91.8 / 90.6 | 51.0 / 52.3 / 49.4 | 88.1 / 92.1 / 92.8 | 80.9 / 83.7 / 81.4 |
| Baseline control (`EDGE_none_yolo11n_scratch`) | 0 / 1 | 90.4 / 91.3 | 50.0 / 49.4 | 88.2 / 90.1 | 83.8 / 86.3 |
| **M1 (fracture-prior pretraining)** | 0 / 1 / 2 | **90.6 / 91.7 / 91.6** | **49.7 / 49.6 / 47.8** | 90.0 / 93.6 / 92.0 | **89.2 / 85.9 / 87.9** |

| Summary | mAP50 | mAP50-95 | Recall |
|---|---|---|---|
| Baseline, 5 runs (mean ± SD) | 90.8 ± 0.7 | 50.4 ± 1.2 | 83.2 |
| M1, 3 runs (mean ± SD) | 91.3 ± 0.6 | 49.0 ± 1.1 | 87.7 |
| M1 − baseline, same seed (s0, s1, s2) | +0.6, −0.1, +1.0 → **+0.5** (paired t-test p = 0.26) | −1.3, −2.7, −1.6 → **−1.9** (p = 0.04) | +4.5 |
| Published reference: LiteFracNet paper | its YOLO11 90.03, its method 93.46 | not reported | — |

**Result: M1 does not pass the module rule.** mAP50 rises slightly (not significant); mAP50-95 falls in every seed.

Per class (mean AP; baseline 5 runs vs M1 3 runs):

| Class (validation boxes) | AP50 baseline → M1 | AP50-95 baseline → M1 |
|---|---|---|
| Transverse Displaced (65) | 80.4 → 83.1 (+2.7) | 32.2 → 33.7 (+1.5) |
| Oblique Displaced (30) | 92.7 → 95.7 (+2.9) | 45.2 → 42.9 (−2.3) |
| Comminuted (15) | 80.7 → 82.2 (+1.4) | 46.0 → 47.1 (+1.1) |
| Transverse (14) | 98.6 → 96.5 (−2.1) | 52.0 → 45.3 (−6.7) |
| Greenstick (10) | 58.4 → 55.2 (−3.2) | 22.5 → 22.5 (0.0) |
| Healthy (7) | 100 → 100 | 73.9 → 73.5 |
| Oblique (7) | 99.6 → 100 | 61.9 → 55.2 (−6.7) |
| Spiral (5) | 97.4 → 100 (+2.6) | 47.3 → 46.4 |
| Segmental (3) | 100 → 100 | 77.1 → 80.4 |
| Linear (1) | 100 → 100 | 46.1 → 43.3 |

The largest class, Transverse Displaced (the main miss source in notes/19), improves in both metrics; the drop in
mAP50-95 comes mostly from box tightness on Transverse and Oblique.

## 4. FracAtlas (zero-shot, 4,058 images): M1 nearly triples fracture AP50

| | AP50 per run | Mean AP50 | Mean AP50-95 |
|---|---|---|---|
| Baseline (5 runs) | 2.7, 5.4, 3.4, 2.3, 2.7 | 3.3 | 0.7 |
| **M1 (3 runs)** | **11.2, 8.9, 7.7** | **9.3** | **2.0** |

Every M1 run is above every baseline run. Fracture knowledge from GRAZPEDWRI-DX transfers to another hospital and
other body regions.

## 5. Why mAP50-95 fell: two measured causes

**(a) M1 learns much faster, then over-fits the box edges** (`experiments/figures/m1_training_curves.png`).

| Epoch | 25 | 50 | 100 | 200 | 300 | mean of last 20 |
|---|---|---|---|---|---|---|
| mAP50, baseline → M1 | 13.1 → 48.2 | 45.5 → 72.3 | 74.9 → 85.8 | 89.6 → 91.4 | 91.3 → 91.0 | 91.0 → 91.4 |
| mAP50-95, baseline → M1 | 5.2 → 22.5 | 21.0 → 36.3 | 36.8 → 43.2 | 47.7 → 46.6 | 47.9 → 46.1 | 48.1 → 45.9 |

M1's mAP50-95 stops rising at about epoch 150 while the baseline keeps improving; at the end M1 has a lower training box
loss (0.90 vs 0.99) but higher validation box and distribution-focal losses (1.94 vs 1.89; 2.98 vs 2.70): the box
regression fits the training boxes and generalises worse.

**(b) The two datasets draw boxes differently.** The pretrained model alone (never trained on HBFMID), applied to the
150 fracture boxes of HBFMID validation:

| AP at IoU 0.10 | AP at IoU 0.25 | AP at IoU 0.50 | AP at IoU 0.75 | Median size of its box vs the HBFMID box |
|---|---|---|---|---|
| 31.6 | 27.2 | 11.6 | 0.2 | width × 0.69, height × 0.76, **area × 0.54** |

It finds a third of HBFMID's fractures without having seen HBFMID (what a fracture looks like transfers), but its boxes
are about half the area of HBFMID's: GRAZPEDWRI-DX radiologists box the fracture line tightly, HBFMID's boxes are
larger. M1 copies the box branch of the detection head together with everything else, so it starts with the wrong box
style.

## 6. Decision and next step

* M1 as built (full transfer) is **not kept** (pre-registered rule: both metrics must improve).
* Kept as evidence: pretraining on fracture boxes transfers fracture knowledge (recall +4.5, FracAtlas AP50 ×2.8,
  learning 3× faster).
* **Next: M1b (fracture-prior pretraining with a fresh box branch)**, config `FP_M1b_yolo11n_scratch`: the same
  pretraining weights, but the box branch of the detection head (`model.23.cv2`, 42 tensors) starts from the standard
  random initialisation and learns HBFMID's box style; everything else (backbone, neck, class branch) is transferred.
  Same 300-epoch recipe; nothing tuned on the validation set. Seeds 0, 1, 2 (≈ 3 GPU-hours).
* Rule for M1b (unchanged): positive mean gain in both mAP50 and mAP50-95 over the same-seed baseline; then grouped
  5-fold cross-validation.
* If M1b also lowers mAP50-95, the next candidate is a shorter HBFMID schedule for pretrained starts, chosen by
  cross-validation folds, not by the official validation set.

Reproduce: `python scripts/m1_curves_figure.py`; box-style check: zero-shot evaluation of
`PRE_grazpedwri_fracture_yolo11n_s0_best.pt` on HBFMID validation with all fracture classes merged.
