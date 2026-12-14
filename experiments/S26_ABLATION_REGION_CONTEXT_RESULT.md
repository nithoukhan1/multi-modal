# S26 — Last ablation: the region/context conditioning matters

Date: 2026-12-14. Commit of the runs: ce9b979. Rule: S25 section 6, fixed before the runs.

## 0. Short answer
**The rule is passed.** With the same fracture-prior start, the full model (ECR-Frac, consistency conditioned on the
fracture region and its context) beats uniform whole-image consistency in both measures. Uniform consistency is no better
than plain corruption augmentation. So what ECR-Frac adds comes from the conditioning, not from consistency as such.

## 1. Integrity
5 of 5 runs complete: Tesla T4, Ultralytics 8.4.220, 200 epochs, 640 px, batch 16, seeds 0–4, same starting weights.
Recorded training arguments identical to the full model; only the consistency settings differ.

## 2. The rule (5 paired seeds, official validation split)

| Measure | Full model | Uniform consistency | Difference | Seeds in favour | p (paired t-test) | Rule |
|---|---|---|---|---|---|---|
| Clean mAP50-95 | 50.82 ± 0.43 | 50.28 ± 0.30 | **+0.54** | **5 of 5** | **0.012** | Pass |
| FracAtlas AP50 | 10.17 ± 1.28 | 8.36 ± 2.01 | +1.81 | 4 of 5 | 0.179 | Pass |
| *Clean mAP50* | 91.61 | 91.35 | +0.26 | 2 of 5 | 0.524 | reported |
| *Degraded, types seen (mAP50-95)* | 47.03 | 47.03 | 0.00 | 3 of 5 | 0.998 | reported |
| *Degraded, types not seen (mAP50-95)* | 41.32 | 40.92 | +0.40 | 3 of 5 | 0.559 | reported |

The mAP50-95 difference is significant, the FracAtlas difference is not.

## 3. Complete ablation (5 seeds each)

| Start | Training | mAP50 | mAP50-95 | Degraded, seen | Degraded, unseen | FracAtlas AP50 |
|---|---|---|---|---|---|---|
| COCO | plain (YOLO11n) | 90.74 | 50.40 | 29.4 | 32.5 | 6.2 |
| COCO | + corruption augmentation | 91.75 | 51.11 | 48.3 | 41.1 | 5.2 |
| COCO | + uniform consistency | 90.94 | 50.19 | 47.2 | 40.5 | 5.9 |
| COCO | + ECR-Frac | 91.89 | **51.61** | 47.0 | 38.2 | 6.4 |
| Fracture prior | plain | 91.12 | 49.60 | 29.3 | 34.0 | 9.2 |
| Fracture prior | + corruption augmentation | 91.76 | 50.27 | 47.9 | 41.9 | 8.3 |
| Fracture prior | + uniform consistency | 91.35 | 50.28 | 47.0 | 40.9 | 8.4 |
| Fracture prior | + ECR-Frac (**full model**) | 91.61 | 50.82 | 47.0 | 41.3 | **10.2** |

ECR-Frac has the highest mAP50-95 and the highest FracAtlas AP50 of the four training types with both starting points.

## 4. Claims, updated

| Claim | Evidence |
|---|---|
| Region/context conditioning improves box quality over uniform consistency | +0.54 mAP50-95, 5 of 5 seeds, p = 0.012 (COCO start: +1.42, 4 of 5, p = 0.099) |
| ECR-Frac transfers better than plain augmentation | +1.91 FracAtlas AP50, 5 of 5, p = 0.005 (S25) |
| It also transfers better than uniform consistency | Trend (+1.81, 4 of 5, p = 0.179) |
| Robustness beyond plain augmentation or uniform consistency | **Not supported**; all three are similar |

## 5. Limitations to state in the paper
* The gains are small (about half a point of mAP50-95) and several tests were made; p-values are reported uncorrected here.
* The ablation replaces two things together, the region/context corruption and the evidence weighting, so it does not show
  which of the two matters more.
* At its operating threshold the full model localises fewer fractures on degraded images than plain augmentation or
  uniform consistency (recall 0.66 against about 0.70 on types not seen), with higher specificity on FracAtlas (0.96
  against 0.91 to 0.93). Its operating point is more conservative.

## 6. Next step
All models are final. The one-time test-set evaluation is ready: `notes/30_FINAL_TEST_GUIDE.md`.
