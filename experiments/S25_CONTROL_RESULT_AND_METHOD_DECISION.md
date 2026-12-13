# S25 — Control result: ECR-Frac stays in the method, with a precise claim

Date: 2026-12-13. Commit of the runs: 0ed8687. Rule: S22 section 3 and S24 section 6, fixed before the runs.

## 0. Short answer
**The rule is passed.** The full model (ECR-Frac + fracture-prior start) beats the control (the same start + plain
corruption augmentation) in both measures. What ECR-Frac adds over plain augmentation is **transfer to a new dataset**;
better box quality is a trend; **robustness is not improved by it**.

## 1. Integrity
5 of 5 runs complete: Tesla T4, Ultralytics 8.4.220, 200 epochs, 640 px, batch 16, seeds 0–4, same fracture-prior weights.
The recorded training arguments are identical to those of the full model for every seed.

## 2. The rule (5 paired seeds, official split)

| Measure | Full model | Control | Difference | Seeds in favour | p (paired t-test) | Rule |
|---|---|---|---|---|---|---|
| Clean mAP50-95 | 50.82 ± 0.43 | 50.27 ± 0.64 | +0.55 | 4 of 5 | 0.228 | Pass |
| FracAtlas AP50 | 10.17 ± 1.28 | 8.26 ± 1.05 | **+1.91** | **5 of 5** | **0.005** | Pass |

Reported next to it, as promised:

| Measure | Full model | Control | Difference | Seeds in favour | p |
|---|---|---|---|---|---|
| Clean mAP50 | 91.61 ± 1.07 | 91.76 ± 0.85 | −0.15 | 3 of 5 | 0.853 |
| Degraded, types seen in training (mAP50-95) | 47.03 ± 1.38 | 47.95 ± 0.58 | −0.91 | 1 of 5 | 0.201 |
| Degraded, types not seen (mAP50-95) | 41.32 ± 1.53 | 41.91 ± 0.76 | −0.59 | 2 of 5 | 0.540 |

The rule asked for the direction of the means and of at least 3 seeds, not for significance. Only the FracAtlas
difference is statistically significant.

## 3. Complete ablation: starting weights × training

| Start | Training | mAP50 | mAP50-95 | Degraded, seen | Degraded, unseen | FracAtlas AP50 |
|---|---|---|---|---|---|---|
| COCO | plain (YOLO11n) | 90.74 | 50.40 | 29.4 | 32.5 | 6.2 |
| COCO | + corruption augmentation | 91.75 | 51.11 | 48.3 | 41.1 | 5.2 |
| COCO | + uniform consistency | 90.94 | 50.19 | 47.2 | 40.5 | 5.9 |
| COCO | + ECR-Frac | 91.89 | 51.61 | 47.0 | 38.2 | 6.4 |
| Fracture prior | plain | 91.12 | 49.60 | 29.3 | 34.0 | 9.2 |
| Fracture prior | + corruption augmentation (control) | 91.76 | 50.27 | 47.9 | 41.9 | 8.3 |
| Fracture prior | + uniform consistency | planned (section 6) | | | | |
| Fracture prior | + ECR-Frac (**full model**) | 91.61 | 50.82 | 47.0 | 41.3 | **10.2** |

Effects averaged over the two starting points (each seed averaged first, n = 5; computed after seeing the results, so
supporting evidence only):

| Effect | mAP50-95 | Degraded, unseen | FracAtlas AP50 |
|---|---|---|---|
| Plain corruption augmentation − plain training | +0.69 (p = 0.089) | +8.29 (p < 0.001) | −0.98 (p = 0.250) |
| ECR-Frac − plain corruption augmentation | +0.53 (p = 0.186) | −1.78 (p = 0.058) | **+1.56 (5 of 5, p = 0.031)** |
| ECR-Frac − plain training | **+1.21 (5 of 5, p = 0.002)** | +6.52 (p = 0.002) | +0.57 (p = 0.515) |
| Fracture prior − COCO | −0.81 (p = 0.015) | +1.82 (p = 0.002) | **+3.26 (5 of 5, p < 0.001)** |

Reading:
* Plain augmentation gives robustness, with a tendency to lose transfer. ECR-Frac keeps most of the robustness without
  that loss, and has slightly better boxes.
* The fracture-prior start gives transfer and costs about 0.8 mAP50-95 on HBFMID.
* The full model is the only one that combines high robustness with high transfer.

## 4. Claims for the paper

| Claim | Status |
|---|---|
| The full model combines robustness and transfer better than every detector with a similar size | Supported (S24 and this report) |
| ECR-Frac improves cross-dataset transfer over plain corruption augmentation | Supported (+1.9 AP50, 5 of 5 seeds) |
| ECR-Frac improves box quality over plain training | Supported in both starting points (+1.2 mAP50-95) |
| ECR-Frac improves box quality over plain augmentation | Trend only, not significant |
| ECR-Frac is more robust than plain augmentation | **Not supported, must not be written** |
| Highest clean accuracy | **Not supported** (S24) |

FracAtlas AP50 stays low in absolute terms (about 10), so transfer is reported as a relative gain.

## 5. Decision
The paper's method is the full model: **ECR-Frac trained from the fracture-prior start** (config
`ECR_FP_ecr_frac_fprior`, plain YOLO11n at inference). This replaces the S20 decision, which judged clean accuracy on the
official split only; the paper now targets robustness and transfer, and all variants tried are reported.

## 6. One ablation before the test set is opened
The new idea in ECR-Frac is that the consistency is conditioned on the fracture region and its context. With the COCO
start it was above uniform consistency (+1.42 mAP50-95, 4 of 5 seeds, p = 0.099), but this is not yet tested in the full
model. After the test set is opened no model should be added, so this run comes first:
`notebooks/ablation_fprior_uniform.ipynb` (config `FP_B03_uniform_consistency_fprior`), 5 seeds, about 6.5 GPU-hours.

**Rule, fixed now:** the region/context conditioning is claimed as a contribution only if the full model beats this
ablation in both clean mAP50-95 and FracAtlas AP50 (means, at least 3 of 5 seeds in each). Otherwise the paper's method
stays, but the contribution is described as consistency training from a fracture prior, and the conditioning is reported
as a variant without measurable benefit.

**Kaggle steps:** import the notebook; add three inputs (`nithoukhan2/hbfmid`, `nithoukhan/fracatlasfigshare`,
`pre-grazpedwri-fracture-harmonised`); GPU T4, Internet on; *Save & Run All*. Return
`FP_B03_uniform_consistency_fprior_s0_report.zip` to `_s4_report.zip`.

## 7. Final test-set evaluation (protocol fixed now, run once after section 6)
* **Models, all seeds, no selection:** YOLOv8n, YOLOv10n, YOLO11n, YOLO12n (5 each), RT-DETR-L (3), LiteFracNet
  re-implementation (3), ECR-Frac (5), and from the fracture prior: plain, corruption augmentation, uniform consistency,
  full model (5 each).
* **Weights:** the saved best checkpoints. Each must first reproduce its recorded validation score, otherwise the run
  stops before the test images are read.
* **Measures:** mAP50 and mAP50-95 on the 64 official test images, and the same degradation benchmark on them. The test
  split has no Linear and no Segmental boxes, so means are over the classes present.
* **Use:** reported as it is, next to the validation results. No setting, model or claim rule is changed afterwards.
* No training is needed; it is a short GPU run.
