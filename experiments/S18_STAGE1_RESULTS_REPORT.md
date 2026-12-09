# S18 — Stage 1 results: LiteFracNet re-implementation, ECR-Frac confirmation, cross-validation baseline

Date: 2026-12-09. Plan and rules: `notes/22_STAGE1_PLAN_AND_KAGGLE_GUIDE.md` (rules fixed on 2026-12-08, before any
result). Runs: 12 Kaggle runs from notebooks `stage1_A/B/C`, all on commit f5a98d3.

## 0. Short answer

| Experiment | Result | Rule | Verdict |
|---|---|---|---|
| 1a LiteFracNet re-implementation (from scratch, 3 seeds) | **89.4 ± 0.2 mAP50, 50.4 ± 0.7 mAP50-95** | reproduced if ≥ 92.5 mAP50 | **Not reproduced** (paper: 93.46). Below our from-scratch YOLO11n in mAP50 (−1.4, p = 0.013), equal in mAP50-95 |
| 1b ECR-Frac (evidence-conditioned region/context consistency), 5 paired seeds | **+1.15 mAP50 (4 of 5 seeds positive, p = 0.032), +1.21 mAP50-95 (5 of 5 positive, p = 0.027)** | ≥ +0.8 and ≥ +0.5, mAP50 positive in ≥ 4 of 5 | **Confirmed** |
| 1c Grouped 5-fold cross-validation of YOLO11n (COCO-pretrained) | 5 folds complete | reference only | Becomes the paired reference for Stage 2 |

ECR-Frac is the first method in this project that beats the YOLO11n baseline in both metrics with a pre-registered
multi-seed rule. It becomes the core of the integrated method. Next: test it, and fracture-prior pretraining, on the
grouped folds (Stage 2a and 2b, section 5).

## 1. Integrity

All 12 runs: commit f5a98d3, Ultralytics 8.4.220, Tesla T4, mixed precision, no smoke mode, full epochs (300 for
LiteFracNet, 200 for the pretrained runs), seed and fold as planned, official split counts 1,347 / 128 / 64 images.
The cross-validation runs read every label (no missing files; 3 images without boxes, as in the dataset).

## 2. 1a — LiteFracNet re-implementation

| Run | mAP50 | mAP50-95 | last-20-epoch mean mAP50-95 | Precision | Recall | FracAtlas AP50 |
|---|---|---|---|---|---|---|
| LiteFracNet s0 | 89.66 | 50.19 | 46.76 | 91.5 | 86.8 | 7.2 |
| LiteFracNet s1 | 89.34 | 49.88 | 46.10 | 88.6 | 78.8 | 4.2 |
| LiteFracNet s2 | 89.31 | 51.26 | 46.82 | 87.2 | 83.4 | 2.7 |
| **LiteFracNet mean ± SD** | **89.44 ± 0.20** | **50.44 ± 0.72** | 46.56 ± 0.40 | 89.1 | 83.0 | 4.7 |
| YOLO11n from scratch, 5 runs | 90.79 ± 0.74 | 50.43 ± 1.23 | 48.14 ± 1.31 | 90.3 | 83.2 | 3.3 |
| Same-seed difference (s0, s1, s2) | −0.25, −2.45, −1.25 | −0.85, −2.41, +1.84 | | | | |

* Training cost: 30.4 s per epoch vs 10.9 s for YOLO11n (2.8×); 2.5 h per run on a T4.
* Verdict: **not reproduced**. Under our protocol LiteFracNet is not better than YOLO11n.
* Possible reasons, from notes/21: the paper's numbers are single runs; its modules were chosen from about 24
  alternatives on the same split (expected chance gain about +2 mAP50); the split of its tables is not stated; our model
  follows its equations and Figure 2, but values the paper does not give were taken from the cited source blocks
  (notes/22, section 3). Size matches (2.40 M parameters vs 2.41 M).
* Use in the paper: a same-protocol comparison row ("LiteFracNet, our re-implementation, 3 seeds"), next to its
  published number with the protocol differences stated.

## 3. 1b — ECR-Frac confirmation (5 paired seeds, COCO-pretrained, 200 epochs)

| Seed | YOLO11n mAP50 | ECR-Frac mAP50 | Δ | YOLO11n mAP50-95 | ECR-Frac mAP50-95 | Δ |
|---|---|---|---|---|---|---|
| 0 | 91.05 | 93.00 | +1.95 | 51.71 | 51.85 | +0.14 |
| 1 | 90.16 | 91.38 | +1.21 | 50.81 | 51.42 | +0.61 |
| 2 | 92.60 | 92.42 | −0.18 | 49.49 | 51.09 | +1.60 |
| 3 (new) | 90.30 | 91.70 | +1.40 | 50.06 | 51.75 | +1.69 |
| 4 (new) | 89.56 | 90.95 | +1.39 | 49.93 | 51.95 | +2.02 |
| **Mean ± SD** | 90.74 ± 1.17 | **91.89 ± 0.82** | **+1.15 ± 0.80** | 50.40 ± 0.87 | **51.61 ± 0.35** | **+1.21 ± 0.80** |

Rule check: +1.15 ≥ +0.8 ✓; +1.21 ≥ +0.5 ✓; mAP50 positive in 4 of 5 seeds ✓ → **confirmed**. Paired t-test
p = 0.032 (mAP50) and 0.027 (mAP50-95).

Supporting measures (5 seeds, ECR-Frac − YOLO11n):

| Measure | Difference | Seeds positive |
|---|---|---|
| Last-20-epoch mean mAP50-95 (less sensitive to the choice of the best epoch) | +0.51 | 3 of 5 |
| Fracture-class macro mAP50-95 | +1.46 | 4 of 5 |
| Precision / recall | +4.1 / +1.9 | 5 / 4 of 5 |
| Seed-to-seed SD of mAP50-95 | 0.35 vs 0.87 | — |
| Corrupted-image mAP50-95, seen corruptions (seeds 3–4) | 0.47 / 0.47 vs 0.28 / 0.32 | 2 of 2 |
| FracAtlas AP50 (zero-shot) | +0.2 (6.4 vs 6.2) | 2 of 5 |

Per class (mean AP50-95 difference): largest gains on Spiral +4.0, Oblique +3.4, Transverse +3.1, Linear +2.0,
Transverse Displaced +1.4; small losses on Healthy −1.0, Segmental −1.0, Comminuted −0.4.

What this means:
* The gain is in both metrics and comes with lower seed-to-seed spread.
* ECR-Frac changes only training (a consistency loss on corrupted views; the teacher is the same model on the clean
  view). The deployed model is a plain YOLO11n: same 2.6 M parameters and same speed. Training takes 2× longer per
  epoch (22 s vs 11 s).
* FracAtlas is unchanged, so the generalisation component must come from elsewhere (fracture-prior pretraining gave
  FracAtlas AP50 ×2–3 in S15–S17).
* Regime: ECR-Frac is confirmed in the COCO-pretrained regime. LiteFracNet was trained from scratch, as in its paper.
  The paper will show both regimes, each with its own YOLO11n baseline.

## 4. 1c — Grouped 5-fold cross-validation of the baseline

All 5 folds finished (YOLO11n, COCO-pretrained, seed 0, 200 epochs; 299–321 validation images per fold). The per-fold
scores stay in the local results folder and are the paired reference for Stage 2. As fixed in notes/19, a module is
kept only if its mean gain over this baseline is positive in both mAP50 and mAP50-95, positive in at least 4 of 5
folds, and its official-split mean does not drop.

## 5. Next step: Stage 2 (two notebooks, can run in parallel)

| Notebook | Runs | Question | Rule (fixed now) | Time (T4) |
|---|---|---|---|---|
| `notebooks/stage2_A_ecr_cv.ipynb` | `ECR_M_ecr_frac` seed 0, folds 0–4 | Does ECR-Frac's gain hold on the grouped folds? | notes/19 module rule against Stage 1c, fold by fold | about 6.5 h |
| `notebooks/stage2_B_fprior_cv.ipynb` | `FP_M1c_yolo11n_flat` seed 0, folds 0–4 (new config: the Stage 1c recipe, but started from the fracture-prior weights instead of COCO) | Is fracture-domain pretraining a better start than COCO on the grouped folds? | same rule | about 3.5 h |

Both notebooks passed a local 1-epoch dry run (one fold each). Notebook B needs, as an extra input, the Kaggle dataset
that holds `PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt` (the same one used for the M1c runs).

After Stage 2: if both pass, the integrated method is ECR-Frac trained from the fracture-prior weights (Stage 2c:
official split 5 seeds + grouped folds + FracAtlas). If only ECR-Frac passes, the method is ECR-Frac with the
fracture prior studied as the generalisation component.
