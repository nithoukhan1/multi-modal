# S27 — Final one-time test-set evaluation

Date: 2026-12-14. Protocol: S25 section 7 and `notes/30_FINAL_TEST_GUIDE.md` section 2, fixed before the test set was
opened. Commit of the run: 45f5c83. **All models and settings are frozen from here.**

## 0. Short answer
1. **Confirmed: robustness to degraded images.** The full model beats all five standard detectors in every seed.
2. **Confirmed: clean accuracy is comparable, not higher.** RT-DETR-L and YOLOv8n have slightly higher means.
3. **Not confirmed on this small test set: the extra gain of the region/context conditioning** over plain augmentation and
   uniform consistency. The means point the same way for mAP50-95, but no interval excludes zero.
4. Plain augmentation and uniform consistency are slightly more robust than the full model on this test set.

## 1. Integrity
51 of 51 checkpoints reproduced their validation scores before the test images were read; file hashes match the local
copies; 64 test images; 136 unit tests passed; one run, no error. Per-image results were recomputed locally from the same
weights for the confidence intervals and agree with the Kaggle scores within 0.06 points in every run and measure.

## 2. Results (64 test images, 640 px; mean ± SD over seeds)

| Model | Seeds | mAP50 | mAP50-95 | Degraded, seen types | Degraded, unseen types |
|---|---|---|---|---|---|
| YOLOv8n | 5 | 91.83 ± 2.94 | 49.10 ± 1.15 | 28.55 ± 1.30 | 32.19 ± 2.41 |
| YOLOv10n | 5 | 87.93 ± 2.84 | 47.50 ± 2.45 | 29.39 ± 1.79 | 32.78 ± 1.80 |
| YOLO11n | 5 | 85.07 ± 4.23 | 46.18 ± 1.27 | 27.94 ± 3.35 | 31.28 ± 3.01 |
| YOLO12n | 5 | 89.55 ± 3.21 | 45.50 ± 2.52 | 28.93 ± 1.48 | 30.88 ± 1.18 |
| RT-DETR-L | 3 | **92.37 ± 2.75** | 49.51 ± 0.82 | 26.51 ± 1.75 | 33.15 ± 2.26 |
| LiteFracNet, our re-implementation (from scratch) | 3 | 90.53 ± 1.33 | **50.57 ± 2.95** | 24.58 ± 1.04 | 29.59 ± 0.41 |
| ECR-Frac (COCO start) | 5 | 89.53 ± 2.01 | 46.17 ± 3.52 | 42.15 ± 2.26 | 35.53 ± 2.08 |
| Fracture prior, plain training | 5 | 91.41 ± 2.55 | 49.02 ± 1.78 | 28.00 ± 1.93 | 33.45 ± 1.07 |
| Fracture prior + corruption augmentation | 5 | 89.39 ± 0.67 | 47.01 ± 1.34 | 44.32 ± 1.24 | 37.78 ± 1.65 |
| Fracture prior + uniform consistency | 5 | 91.66 ± 3.34 | 47.56 ± 0.97 | **44.58 ± 2.21** | **38.56 ± 2.48** |
| **Full model** (ECR-Frac + fracture prior) | 5 | 91.32 ± 1.58 | 48.67 ± 1.67 | 42.37 ± 0.35 | 37.37 ± 1.04 |

Degraded = mean mAP50-95 over the degradation types seen / not seen in training.

## 3. Full model minus each comparison model
Seeds in favour, paired t-test by seed (p), and Holm correction over the five standard detectors (pH).

| Against | mAP50 | mAP50-95 | Degraded, seen | Degraded, unseen |
|---|---|---|---|---|
| YOLOv8n | −0.50 (2/5, p 0.80) | −0.43 (2/5, p 0.67) | **+13.82** (5/5, pH < 0.001) | **+5.18** (5/5, p 0.020, pH 0.061) |
| YOLOv10n | +3.40 (5/5, p 0.087) | +1.17 (4/5, p 0.45) | **+12.98** (5/5, pH < 0.001) | **+4.59** (5/5, p 0.004, pH 0.017) |
| YOLO11n | +6.25 (5/5, p 0.018, pH 0.089) | +2.49 (4/5, p 0.080) | **+14.43** (5/5, pH 0.001) | **+6.09** (5/5, p 0.023, pH 0.061) |
| YOLO12n | +1.78 (3/5, p 0.35) | +3.17 (3/5, p 0.14) | **+13.44** (5/5, pH < 0.001) | **+6.49** (5/5, p 0.001, pH 0.006) |
| RT-DETR-L | −1.30 (1/3, p 0.29) | −0.35 (2/3, p 0.80) | **+15.79** (3/3, pH 0.006) | +4.18 (3/3, p 0.053, pH 0.061) |
| Fracture prior + corruption augmentation | +1.93 (5/5, p 0.10) | +1.66 (3/5, p 0.28) | −1.95 (0/5, p 0.018) | −0.41 (1/5, p 0.70) |
| Fracture prior + uniform consistency | −0.33 (3/5, p 0.75) | +1.11 (3/5, p 0.33) | −2.21 (2/5, p 0.088) | −1.19 (2/5, p 0.44) |

### 95 % confidence intervals over images and seeds (2,000 paired resamples)

| Against | Clean mAP50-95 | Degraded, seen | Degraded, unseen |
|---|---|---|---|
| YOLOv8n | −5.9 to +2.7 | **+9.1 to +17.8** | **+1.0 to +9.5** |
| YOLOv10n | −4.1 to +3.2 | **+9.0 to +16.6** | **+1.3 to +7.7** |
| YOLO11n | −2.4 to +5.0 | **+10.0 to +19.0** | **+2.3 to +10.3** |
| YOLO12n | −4.1 to +4.5 | **+9.1 to +16.8** | **+2.6 to +9.5** |
| RT-DETR-L | −7.2 to +1.0 | **+10.7 to +19.4** | −0.2 to +7.2 |
| Fracture prior + corruption augmentation | −2.7 to +4.2 | −3.7 to +0.7 | −2.8 to +1.9 |
| Fracture prior + uniform consistency | −3.2 to +4.1 | −4.6 to +0.1 | −4.0 to +1.5 |

The clean intervals use the project's own evaluator, whose image preparation differs slightly from Ultralytics; its clean
differences are smaller for the two ablations (+0.14 and +0.70 instead of +1.66 and +1.11).

## 4. How much this test set can show
64 images and 66 boxes; Greenstick has 1 box, Oblique 2, Healthy 3, Spiral 3, and Linear and Segmental none. Every class
counts equally in mAP, so a few boxes move the clean score by several points. The clean intervals are 6 to 9 points wide.
The test set can confirm the large robustness effect; it cannot confirm or refute effects of half a point to two points.

## 5. Final claims for the paper

| Claim | Validation (128 images) | Test (64 images) | FracAtlas (4,058 images) | In the paper |
|---|---|---|---|---|
| Full model is far more robust than standard detectors | yes | **yes** | – | Main claim 1 |
| Full model transfers better to a new dataset than small YOLO models, at no extra inference cost | – | – | +3.2 to +4.0 AP50, 5 of 5 seeds | Main claim 2 |
| ECR-Frac transfers better than plain augmentation | – | – | +1.91, 5 of 5, p = 0.005 | Main claim 3 |
| Region/context conditioning improves box quality | +0.54, 5 of 5, p = 0.012 | +1.11, 3 of 5, not significant | – | Validation result, stated as not confirmed on the test set |
| Clean accuracy comparable to the best detectors | yes | yes | – | Stated plainly |
| Highest clean accuracy; more robust than plain augmentation | no | no | – | Never claimed |

FracAtlas results also took part in the method decisions (S24 to S26), which the paper must state.

## 6. Next step
Writing. Suggested order: Methods and Experimental setup, Results, Discussion and limitations, Introduction and related
work, Abstract. Every number is checked against the results folder.
