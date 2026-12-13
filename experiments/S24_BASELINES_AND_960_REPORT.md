# S24 — Full comparison on the official split: five baselines, 960 px confirmation, and what it means for the paper

Date: 2026-12-13. Commit of the runs: f701d1d. Rules: `experiments/S23_IMAGE_SIZE_STUDY_REPORT.md` section 5 and
`notes/29_BASELINE_RUNS_PLAN_AND_GUIDE.md`, both fixed before the runs. Full table with all tests:
`experiments/S24_comparison_table.generated.md` (made by `scripts/comparison_table.py`).

## 0. Short answer
1. **960 px fails its rule. The paper stays at 640 px.**
2. **On clean-image accuracy our models are level with the strongest small YOLO models, not above all of them.** YOLO12n
   and YOLOv8n have a higher mean mAP50 than our models.
3. **On degraded images our models are far ahead of every baseline,** in every seed.
4. **On FracAtlas the full model (ECR-Frac + fracture-prior start) is ahead of all small YOLO models** and level with
   RT-DETR-L, which has 12 times more parameters.
5. **One control decides the method claim:** plain corruption augmentation alone gives the same robustness.

## 1. Integrity
24 of 24 runs complete: Tesla T4, Ultralytics 8.4.220, 200 epochs, batch 16 used, no memory error, no NaN, trained and
tested at the stated size. YOLOv8n seed 0 was repeated and gave exactly the same scores as the first run.

## 2. 960 px confirmation (official split, 3 paired seeds)

| Comparison | mAP50 | mAP50-95 | Seeds in favour (mAP50-95) |
|---|---|---|---|
| ECR-Frac: 960 minus 640 | −0.10 | **−1.74** | 0 of 3 |
| YOLO11n: 960 minus 640 | +1.10 | **−1.09** | 0 of 3 |
| ECR-Frac minus YOLO11n, both at 960 | −0.20 | +0.13 | 2 of 3 |

Rule: continue to 5 seeds only if ECR-Frac gains at least +0.5 mAP50-95 with mAP50 not lower. Both parts fail, so seeds 3
and 4 are not run. The gain seen on the tuning folds did not repeat. In the paper: image-size table (640 against 960,
3 seeds), showing that 2.3 times the computation brings no box-quality gain on this dataset.

## 3. Main table (official validation split, 640 px, COCO start unless stated; mean ± SD over seeds)

| Model | Seeds | Parameters (M) | GFLOPs | mAP50 | mAP50-95 | Degraded, seen types | Degraded, unseen types | FracAtlas AP50 |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n | 5 | 3.13 | 8.6 | 92.09 ± 1.39 | 50.29 ± 0.62 | 29.6 | 32.8 | 6.5 |
| YOLOv10n | 5 | 2.28 | 6.7 | 91.57 ± 0.75 | 50.15 ± 0.89 | 31.6 | 35.7 | 7.0 |
| YOLO11n | 5 | 2.60 | 6.4 | 90.74 ± 1.17 | 50.40 ± 0.87 | 29.4 | 32.5 | 6.2 |
| YOLO12n | 5 | 2.57 | 7.4 | **92.27 ± 1.07** | 50.95 ± 0.31 | 30.8 | 33.0 | 7.0 |
| RT-DETR-L | 3 | 32.0 | 105.4 | 91.44 ± 1.58 | 49.56 ± 0.88 | 27.0 | 31.6 | **10.5** |
| LiteFracNet, our re-implementation (from scratch) | 3 | 2.39 | 7.9 | 89.44 ± 0.20 | 50.44 ± 0.72 | 27.8 | 31.5 | 4.7 |
| YOLO11n + corruption augmentation (ECR-B01) | 5 | 2.60 | 6.4 | 91.75 ± 1.30 | 51.11 ± 0.57 | **48.3** | 41.1 | 5.2 |
| **ECR-Frac** (region/context consistency) | 5 | 2.60 | 6.4 | 91.89 ± 0.82 | **51.61 ± 0.35** | 47.0 | 38.2 | 6.4 |
| **ECR-Frac + fracture-prior start** (full model, ECR-FP) | 5 | 2.58 | 6.4 | 91.61 ± 1.07 | 50.82 ± 0.43 | 47.0 | **41.3** | 10.2 |

Degraded = mean mAP50-95 over the degradation types seen / not seen in ECR-Frac training. FracAtlas = fracture AP50
without any training on it. Parameters and GFLOPs are those logged on Kaggle.

## 4. Significance against the five COCO-start baselines
Paired t-test by seed, Holm correction over the five baselines. An unpaired Welch test was also computed, because a seed
links runs of different architectures only loosely. It changes no conclusion below except where stated.

| Measure | ECR-Frac | Full model (ECR-Frac + fracture-prior start) |
|---|---|---|
| mAP50 | no significant difference from any baseline | no significant difference from any baseline |
| mAP50-95 | higher mean than all five (+0.66 to +1.89); after correction significant only against YOLOv8n | no significant difference (−0.13 to +1.05) |
| Degraded, seen types | +15.5 to +19.8, significant against all five | +15.5 to +19.4, significant against all five |
| Degraded, unseen types | +2.5 to +6.8, significant against all five | +5.6 to +9.0, significant against all five |
| FracAtlas AP50 | no gain; RT-DETR-L is 5.6 higher | +3.2 to +4.0 over every small YOLO, all seeds in favour; after correction significant against YOLOv8n and YOLO11n, p = 0.118 against YOLOv10n and YOLO12n (with the Welch test, significant against all four); level with RT-DETR-L |

With five seeds and 128 validation images, "no significant difference" does not prove that models are equal.

## 5. What the paper can and cannot claim

| Claim | Status |
|---|---|
| Much more robust to image degradation than all baselines | Supported |
| Better transfer to FracAtlas than small YOLO models at no extra inference cost; level with a model 12 times larger | Supported; absolute AP50 is low (about 10), so it is a relative gain, not clinical usefulness |
| Clean accuracy comparable to the best baselines | Supported |
| Highest mAP50, or "beats all baselines" on clean images | **Not supported** (YOLO12n and YOLOv8n are higher) |
| The consistency part of ECR-Frac is what gives the robustness | **Not supported so far**: plain corruption augmentation is as robust or better (48.3 / 41.1 against 47.0 / 38.2) |

## 6. Next experiment: the control that decides the method claim
`notebooks/control_fprior_corruptaug.ipynb` (config `FP_B01_yolo11n_corruptaug_fprior`): fracture-prior start + plain
corruption augmentation, seeds 0–4, official split, 640 px, about 4 GPU-hours. It is the full model with ECR-Frac replaced
by ordinary augmentation.

**Rule, fixed in S22 section 3 before this run:** the full model must beat this control in both clean mAP50-95 and
FracAtlas AP50 (means, at least 3 of 5 seeds in each). Robustness is reported next to it whatever it shows.

* **Pass:** the full model is the paper's method. Next: one-time test-split evaluation, then writing.
* **Fail:** ECR-Frac adds nothing over ordinary augmentation in the full model. The method would reduce to the
  fracture-prior start plus augmentation, whose novelty is weak, and the direction is decided again before writing.

**Kaggle steps:** import the notebook; add three inputs (`nithoukhan2/hbfmid`, `nithoukhan/fracatlasfigshare`, and from
*Your Work* `pre-grazpedwri-fracture-harmonised`, the same weights dataset as in Stage 2c); GPU T4, Internet on;
*Save & Run All*. Return `FP_B01_yolo11n_corruptaug_fprior_s0_report.zip` to `_s4_report.zip`.

Because ECR-Frac did not clearly beat plain augmentation from the COCO start (S21), either outcome is realistic.
