# S16 — FracPrior-YOLO (Fracture-Prior YOLO), M1b (fracture-prior pretraining with a fresh box branch): result

Date: 2026-12-06. Commit used on Kaggle: 488c878 (3 runs, Tesla T4). Every run logged "Transferred 493/499 items"
and "re-initialised 42 tensors under model.23.cv2", i.e. M1b was applied as designed.

## 1. HBFMID official validation split, same seed as the baseline YOLO11n (`B2_yolo11n_scratch`)

| Seed | mAP50: baseline → M1 → M1b | mAP50-95: baseline → M1 → M1b | Recall: baseline → M1b |
|---|---|---|---|
| 0 | 89.9 → 90.6 → **92.0** | 51.0 → 49.7 → **49.4** | 80.9 → 87.5 |
| 1 | 91.8 → 91.7 → **86.5*** | 52.3 → 49.6 → **49.6** | 83.7 → 84.8 |
| 2 | 90.6 → 91.6 → **90.5** | 49.4 → 47.8 → **47.1** | 81.4 → 87.5 |
| Mean change vs baseline | M1 +0.5, **M1b −1.1** | M1 −1.9, **M1b −2.2** (paired p = 0.02) | **+4.6** |

\* Ultralytics 8.4.220 keeps the checkpoint with the highest validation mAP50-95 (fitness weights 0/0/0/1). For seed 1
that was epoch 100 (mAP50 86.6, mAP50-95 49.7); its last-20-epoch mean mAP50 is 90.7. The same rule applies to every run,
including the baselines.

FracAtlas (zero-shot) fracture AP50: baseline 3.3 (5 runs) → M1 9.3 → **M1b 8.7** (10.1, 6.9, 9.1).

Per class (AP50-95, baseline 5 runs → M1b 3 runs): Transverse Displaced 32.2 → 34.4 (+2.2, largest class, 65 boxes),
Segmental 77.1 → 84.6, Greenstick 22.5 → 22.3, Comminuted 46.0 → 45.1, Oblique Displaced 45.2 → 40.8, Transverse
52.0 → 47.7, Oblique 61.9 → 56.1, Spiral 47.3 → 40.8, Linear 46.1 → 42.0.

**M1b does not pass** (mAP50-95 lower in all three seeds).

## 2. What M1b teaches us

Re-initialising the box branch changed nothing measurable: validation box-distribution loss 2.98 (M1 2.98, baseline
2.70), mAP50-95 peak again early (epochs 100–190) and below the baseline. So the box-style difference is **not stored in
the head**; it is in the pretrained backbone and neck features that the box branch reads.

COCO pretraining does not lower mAP50-95 (COCO-pretrained YOLO11n 91.3 / 50.7 vs scratch 90.8 / 50.4), so pretraining
itself is not the problem; the fracture-specific prior from GRAZPEDWRI-DX is.

## 3. The box-style mismatch, measured on HBFMID **training** images (no validation data used)

The plain pretrained model (`PRE_grazpedwri_fracture_yolo11n`, never trained on HBFMID) on the 1,347 HBFMID training
images, 1,494 fracture boxes, 306 matched (score > 0.25, IoU ≥ 0.1):

| | Median | 25th–75th percentile |
|---|---|---|
| Width of its box / HBFMID box | **0.75** | 0.64–0.90 |
| Height of its box / HBFMID box | **0.84** | 0.70–1.00 |
| Area | 0.64 | — |

(The validation set gave the same direction: 0.69 / 0.76; S15.)

## 4. Next: M1c (fracture-prior pretraining with box-style harmonisation)

* Pretrain again on GRAZPEDWRI-DX with every fracture box enlarged about its centre to HBFMID's annotation style:
  width × 1.33, height × 1.19 (= 1 / the training-set medians above), clipped to the image. Config
  `PRE_grazpedwri_fracture_harmonised_yolo11n` (`box_scale: [1.33, 1.19]`); labels are rewritten at run time, images are
  linked, the uploaded dataset is unchanged. Checked locally that Ultralytics reads the enlarged boxes (ratio 1.33 / 1.19).
* Then `FP_M1c_yolo11n_scratch` (full transfer, same 300-epoch recipe), seeds 0, 1, 2.
* The scale factors come from the training set only and are fixed before any M1c result.
* Rule unchanged: keep only if the mean gain over the same-seed baseline is positive in both mAP50 and mAP50-95.
* If M1c also lowers mAP50-95, the GRAZPEDWRI-DX prior is kept only as the generalisation component (FracAtlas AP50 × 2.6–2.8,
  recall + 4.5) and the HBFMID gain has to come from M2 (subtle-fracture scale path) and M3 (noise-aware box learning).

Cost: pretraining ≈ 4 h + 3 HBFMID runs ≈ 3 h.
