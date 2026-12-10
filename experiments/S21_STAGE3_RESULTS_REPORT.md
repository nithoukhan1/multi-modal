# S21 — Stage 3 results: ECR-Frac from scratch and the 5-seed ECR-Frac ablation

Date: 2026-12-11. Rules: `experiments/S20_STAGE2C_RESULTS_REPORT.md` section 7 (fixed before any Stage 3 result).
Runs: 11 Kaggle runs from notebooks `stage3_A/B/C`, all on commit 7de3fbe.

## 0. Short answer

| Rule | Result | Verdict |
|---|---|---|
| 1. ECR-Frac from scratch vs our scratch YOLO11n: ≥ +0.8 mAP50 and ≥ +0.5 mAP50-95; above our LiteFracNet re-implementation in both metrics | 90.18 / 49.39 vs 90.79 / 50.43 (−0.60 / −1.04); vs LiteFracNet 89.44 / 50.44 (+0.75 / −1.05) | **Fail** |
| 2. Components (pretrained, 5 paired seeds): ECR-Frac − uniform consistency (B03) and ECR-Frac − corruption augmentation (B01) positive in both means, ≥ 4 of 5 seeds in one metric | vs B03: **+0.95 / +1.42 (4 / 4 of 5)** ✓; vs B01: +0.14 / +0.50 (2 / 3 of 5) ✗ | **Fail** |
| ECR-Frac vs the PDAD-style degradation predictor (B04), reported | −0.27 / −0.05 (1 / 1 of 5) | No advantage |

**What this means:** ECR-Frac's gain over YOLO11n in the pretrained regime (+1.15 / +1.21, S18) is real, but most of it
comes from training on corrupted images, which plain corruption augmentation and the PDAD-style competitor also give.
ECR-Frac's own new part (evidence-conditioned region/context consistency) is shown to matter only relative to uniform
consistency, which on its own lowers accuracy. From scratch, ECR-Frac does not improve clean accuracy. Under the
pre-registered rules, ECR-Frac is **not** a novel method that shows each component's own gain.

## 1. Integrity

All 11 runs: commit 7de3fbe, Ultralytics 8.4.220, Tesla T4, seeds as planned. ECR-Frac scratch: `yolo11n.yaml`, no
pretrained weights, 300 epochs (20.7 s per epoch). Ablation models: COCO-pretrained, 200 epochs.

## 2. From scratch (LiteFracNet's protocol), official split

| Model | Runs | mAP50 | mAP50-95 | Last-20 mAP50-95 | Recall | FracAtlas AP50 | Corrupted mAP50-95 (seen / unseen) |
|---|---|---|---|---|---|---|---|
| YOLO11n | 5 | **90.79 ± 0.74** | **50.43 ± 1.23** | **48.14** | 83.2 | 3.3 | 28.5 / 31.9 |
| LiteFracNet (our re-implementation) | 3 | 89.44 ± 0.20 | 50.44 ± 0.72 | 46.56 | 83.0 | 4.7 | 27.8 / 31.5 |
| ECR-Frac | 5 | 90.18 ± 1.59 | 49.39 ± 1.23 | 47.09 | **85.2** | 3.7 | **45.7 / 38.2** |

Per seed ECR-Frac (mAP50 / mAP50-95): 90.77 / 48.83, 92.58 / 50.19, 89.97 / 50.79, 89.05 / 49.53, 88.55 / 47.63.
Same-seed pairs with YOLO11n (seeds 0–2): +0.35 / −0.98. ECR-Frac from scratch keeps its robustness gain
(+17 seen, +6 unseen corruptions) and finds more fractures (recall +2 to +4.5), but places boxes less precisely.

## 3. ECR-Frac ablation, pretrained, 5 paired seeds, official split

| Model | What it adds | mAP50 | mAP50-95 | Fracture macro mAP50-95 | Precision | Corrupted mAP50-95 seen / unseen | FracAtlas |
|---|---|---|---|---|---|---|---|
| YOLO11n | — | 90.74 ± 1.17 | 50.40 ± 0.87 | 48.09 | 89.4 | 30.2 / 32.1 (2 seeds) | 6.2 |
| B01 | corruption augmentation | 91.75 ± 1.30 | 51.11 ± 0.57 | 48.96 | 90.3 | **48.3 / 41.1** | 5.2 |
| B03 | + uniform clean-vs-corrupted consistency | 90.94 ± 1.75 | 50.19 ± 1.36 | 47.92 | 88.3 | 47.2 / 40.5 | 5.9 |
| **ECR-Frac** | + region/context corruption, evidence-conditioned weighting | 91.89 ± 0.82 | 51.61 ± **0.35** | **49.55** | **93.5** | 47.0 / 38.2 | 6.4 |
| B04 (PDAD-style competitor) | corruption augmentation + training-only degradation predictor | **92.16 ± 0.73** | **51.66** ± 1.08 | 49.44 | 91.9 | 47.9 / 39.5 | **7.0** |

Paired differences (5 seeds; seeds positive):

| Comparison | mAP50 | mAP50-95 | Fracture macro mAP50-95 |
|---|---|---|---|
| B01 − YOLO11n (corruption augmentation) | +1.01 (4) | +0.71 (4) | +0.87 (3) |
| B03 − B01 (uniform consistency) | −0.80 (2) | −0.92 (2) | −1.04 (1) |
| ECR-Frac − B03 (evidence-conditioned region/context) | **+0.95 (4)** | **+1.42 (4)** | **+1.63 (5)** |
| ECR-Frac − B01 (consistency, net) | +0.14 (2) | +0.50 (3) | +0.59 (5) |
| ECR-Frac − B04 | −0.27 (1) | −0.05 (1) | +0.11 (3) |
| ECR-Frac − YOLO11n (S18) | +1.15 (4) | +1.21 (5) | +1.46 (4) |

What holds up:
* Exposure to degraded images during training is the effective ingredient (+1.0 to +1.4 mAP50, +0.7 to +1.3 mAP50-95,
  +15 to +18 corrupted mAP50-95), at zero inference cost, in the pretrained regime.
* Uniform consistency on top of augmentation hurts; ECR-Frac's evidence-conditioned region/context weighting removes
  that harm and gives the most stable model (mAP50-95 SD 0.35 vs 0.57–1.36) with the highest precision and the best
  fracture-class mAP50-95, but its net gain over plain augmentation is small and not consistent across seeds.
* A training-only degradation predictor (B04, after Gu & Chen 2026, PDAD) is as good as ECR-Frac.

## 4. Where the project stands

| Claim the user wants | Status |
|---|---|
| Beat YOLO11n in mAP50 and mAP50-95 on the official split | ✓ pretrained regime (ECR-Frac, B04, B01); ✗ from scratch |
| Each component shows its own gain | ✗ for ECR-Frac's consistency over augmentation |
| Beat SOTA | ✓ against our same-protocol LiteFracNet re-implementation (89.4 / 50.4); ✗ against its published 93.46 |
| Generalisation (FracAtlas) | fracture-prior start +3.0 AP50 (5 of 5), studied variant (S20) |

The direction decision for the paper is in the thread reply of 2026-12-11.
