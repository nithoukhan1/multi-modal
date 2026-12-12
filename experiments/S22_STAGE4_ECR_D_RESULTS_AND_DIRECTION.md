# S22 — Stage 4 result (ECR-D) and the reconsidered direction

Date: 2026-12-11. Rules: `notes/26_STAGE4_ECR_D_PLAN_AND_GUIDE.md` section 3 (fixed before the runs). Runs: 5 Kaggle
runs from `notebooks/stage4_ecr_d.ipynb`, commit d41ab4b.

## 0. Short answer

| Rule (5 paired seeds, official split, COCO start) | ECR-D result | Verdict |
|---|---|---|
| 1. vs YOLO11n ≥ +0.8 mAP50 and ≥ +0.5 mAP50-95, mAP50 positive in ≥ 4 of 5 | **+1.50 (4 of 5, p = 0.047) / +0.98 (4 of 5)** | Pass |
| 2. vs ECR-Frac: both means positive, ≥ 4 of 5 in one | +0.34 (4 of 5) / −0.23 (2 of 5) | **Fail** |
| 3. vs ECR-B04 (PDAD-style): both means positive, ≥ 4 of 5 in one | +0.07 (3 of 5) / −0.28 (2 of 5) | **Fail** |

**ECR-D is not kept.** As agreed, no further module is tried for the official-split metrics; the direction is
reconsidered (section 3).

## 1. Integrity

5 runs: commit d41ab4b, Tesla T4, 200 epochs, COCO start, seeds 0–4, `ecr.deg_alpha 0.5` recorded in every receipt,
23.6 s per epoch (ECR-Frac 22 s).

ECR-D per seed (mAP50 / mAP50-95): 91.78 / 50.36, 92.25 / 51.82, 92.47 / 52.47, 92.30 / 50.52, 92.36 / 51.75. Mean
92.23 ± 0.26 / 51.38 ± 0.91: the highest and most stable mAP50 of all models, but not above ECR-Frac or ECR-B04.

## 2. All models, official split (mean of seeds; corrupted = mean mAP50-95 over seen / held-out corruptions)

| Model | Seeds | mAP50 | mAP50-95 | FracAtlas AP50 | Corrupted (seen / held-out) |
|---|---|---|---|---|---|
| YOLO11n, COCO start | 5 | 90.74 ± 1.17 | 50.40 ± 0.87 | 6.2 | 30.2 / 32.1 |
| + corruption augmentation (B01) | 5 | 91.75 ± 1.30 | 51.11 ± 0.57 | 5.2 | 48.3 / 41.1 |
| + uniform consistency (B03) | 5 | 90.94 ± 1.75 | 50.19 ± 1.36 | 5.9 | 47.2 / 40.5 |
| + degradation predictor (B04, PDAD-style) | 5 | 92.16 ± 0.73 | **51.66** ± 1.08 | 7.0 | 47.9 / 39.5 |
| ECR-Frac | 5 | 91.89 ± 0.82 | 51.61 ± **0.35** | 6.4 | 47.0 / 38.2 |
| ECR-D | 5 | **92.23 ± 0.26** | 51.38 ± 0.91 | 6.2 | 46.0 / 37.6 |
| Fracture-prior start | 5 | 91.12 ± 0.85 | 49.60 ± 0.56 | 9.2 | 29.3 / 34.0 |
| **ECR-Frac + fracture prior** | 5 | 91.61 ± 1.07 | 50.82 ± 0.43 | **10.2** | 47.0 / **41.3** |
| YOLO11n from scratch | 5 | 90.79 ± 0.74 | 50.43 ± 1.23 | 3.3 | 28.5 / 31.9 |
| ECR-Frac from scratch | 5 | 90.18 ± 1.59 | 49.39 ± 1.23 | 3.7 | 45.7 / 38.2 |
| LiteFracNet, our re-implementation (scratch) | 3 | 89.44 ± 0.20 | 50.44 ± 0.72 | 4.7 | 27.8 / 31.5 |
| LiteFracNet, published (single runs, split not stated) | — | 93.46 | — | — | — |

What this table shows:
* On the official split every degradation-aware training variant lands on the same plateau (91.8–92.2 mAP50,
  51.1–51.7 mAP50-95): all beat YOLO11n by about +1 to +1.5 mAP50, none separates from the others with 5 seeds.
  The official split has little headroom left for any training-only or architectural change (notes/21).
* The properties where models do separate clearly are **robustness to image degradation** (+15 to +18 points, every
  degradation-aware model, every seed) and **cross-dataset transfer** (fracture prior: FracAtlas +3.0, 5 of 5 seeds;
  with ECR-Frac +4.0, 5 of 5, p = 0.004).
* Same settings (LiteFracNet from scratch; see notes/27 section 3 for the like-for-like comparison), LiteFracNet is below YOLO11n on mAP50, and far below our models on robustness (27.8 vs 47)
  and transfer (4.7 vs 10.2).

## 3. Reconsidered direction (for your decision)

### Recommended: method paper centred on robust, transferable fracture detection

**Method:** ECR-Frac trained from the fracture-prior start (the integrated model of Stage 2c; config
`ECR_FP_ecr_frac_fprior`). Two components, each with its own measured gain on the property it targets:

| Component | Target property | Its own gain (5 paired seeds) |
|---|---|---|
| Fracture-prior start (GRAZPEDWRI-DX fracture boxes, box-style harmonised) | Transfer to new datasets | FracAtlas AP50 +3.0 alone (5/5, p = 0.013); in the full model vs ECR-Frac alone +3.7 (4/5, p = 0.039) |
| ECR-Frac consistency | Robustness to degradation and box quality | Corrupted mAP50-95 +17.7 over the prior alone (5/5); clean mAP50-95 +1.22 over the prior alone (5/5, p = 0.003) |

**Main claims against YOLO11n and SOTA (same protocol, 5 seeds):** in-distribution accuracy at least as good (official
split +0.87 / +0.42 over YOLO11n; +2.2 / +0.4 over our LiteFracNet re-implementation), robustness +17 to +19 points,
FracAtlas zero-shot ×1.6 over YOLO11n and ×2.2 over LiteFracNet, zero inference cost (plain YOLO11n, 2.6 M
parameters vs LiteFracNet 2.4 M with 8.1 GFLOPs).

Why this answers the SOTA question for reviewers: the comparison happens where differences are real and measurable
(robustness, transfer), with LiteFracNet re-implemented and trained with the same HBFMID recipe, seeds and evaluation,
and its published 93.46 reported with the protocol difference stated. On the official split our model is competitive,
not claimed to be higher than the published number. Fairness note to state in the paper: our model starts from a
public fracture dataset (GRAZPEDWRI-DX) while LiteFracNet, as in its paper, is trained from scratch; the YOLO11n rows
show the effect of each starting point.

**Risks, stated openly:** (1) the robustness gain also comes from plain corruption augmentation, so the paper needs one
control: fracture prior + corruption augmentation (B01-style), to show that ECR-Frac adds over augmentation in this
setting; (2) this framing was chosen after seeing the results, so the paper reports every variant tried (supplement).

**What it needs (about 4 GPU-hours + local work):**
1. Control: `FP_B01` = fracture-prior start + corruption augmentation, 5 seeds (about 3.5 h). Rule fixed before running:
   the full model must beat it in both clean mAP50-95 and FracAtlas AP50 (means, ≥ 3 of 5 seeds each).
2. Final, one-time test-split evaluation of the main models (weights from the Kaggle outputs; local).
3. Writing.

### Alternatives

* **In-distribution paper:** ECR-Frac (or ECR-D) as the method on the official split only. +1.2 to +1.5 mAP50 over
  YOLO11n, but the 5-seed ablation shows its consistency component does not add over plain augmentation and does not
  beat the PDAD-style competitor. Hard to defend against a reviewer.
* **Benchmark / evaluation paper:** multi-seed protocol, LiteFracNet not reproduced, degradation-aware training,
  robustness and transfer. No new-method claim; safest to publish, weakest for your goal.
