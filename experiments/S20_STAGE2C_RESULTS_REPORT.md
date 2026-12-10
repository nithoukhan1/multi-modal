# S20 — Stage 2c results: the integrated method (ECR-Frac + fracture prior) and the full ablation; Stage 3 plan

Date: 2026-12-10. Rules: `experiments/S19_STAGE2_RESULTS_REPORT.md` section 5 (fixed before any Stage 2c result).
Runs: 15 Kaggle runs from notebooks `stage2c_A/B/C`, all on commit 1e68a62.

## 0. Short answer

| Rule | Result | Verdict |
|---|---|---|
| 1. Fracture prior alone not lower than YOLO11n on the official split by more than one paired SD | +0.38 mAP50; −0.80 mAP50-95 (paired SD 1.17; lower in 4 of 5 seeds) | Pass (narrow) |
| 2. Integrated method vs YOLO11n: ≥ +0.8 mAP50 and ≥ +0.5 mAP50-95, mAP50 positive in ≥ 4 of 5 seeds | +0.87 mAP50 (4 of 5) ✓; **+0.42 mAP50-95** ✗ | **Fail** (narrow) |
| 3. Each component adds | Integrated vs ECR-Frac alone, official split: −0.28 mAP50, **−0.79 mAP50-95 (lower in 5 of 5 seeds, p = 0.002)**; on the grouped folds it is not above either single component | **Fail** |
| 4. FracAtlas above ECR-Frac alone in ≥ 4 of 5 seeds | +3.7 AP50 (4 of 5) | Pass |

**Decision (as fixed in S19): the paper's method is ECR-Frac (evidence-conditioned region/context consistency) alone.**
The fracture-prior start is reported as a studied variant: it raises FracAtlas zero-shot AP50 by +3.0 (5 of 5 seeds,
p = 0.013) but lowers official-split mAP50-95, and adding it to ECR-Frac removes ECR-Frac's mAP50-95 gain.

## 1. Integrity

All 15 runs: commit 1e68a62, Ultralytics 8.4.220, Tesla T4, 200 epochs, seeds and folds as planned; every run loaded
`PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt` from `nithoukhan/pre-grazpedwri-fracture-harmonised`.

## 2. Official split, 5 seeds each (COCO-pretrained regime, 200 epochs)

| Model | mAP50 | mAP50-95 | Last-20 mAP50-95 | Fracture macro mAP50-95 | Recall | FracAtlas AP50 | Corrupted mAP50-95 (seen) |
|---|---|---|---|---|---|---|---|
| YOLO11n (COCO start) | 90.74 ± 1.17 | 50.40 ± 0.87 | 46.91 | 48.09 | 86.5 | 6.2 | 28.0 / 32.5 (s3, s4) |
| **ECR-Frac (COCO start)** | **91.89 ± 0.82** | **51.61 ± 0.35** | 47.42 | **49.55** | 88.3 | 6.4 | **47.1** |
| Fracture-prior start | 91.12 ± 0.85 | 49.60 ± 0.56 | 47.32 | 47.14 | 85.6 | 9.2 | 29.3 |
| ECR-Frac + fracture prior | 91.61 ± 1.07 | 50.82 ± 0.43 | **48.02** | 48.37 | **88.4** | **10.2** | 47.0 |

Paired differences (5 seeds; positive seeds in brackets):

| Comparison | mAP50 | mAP50-95 | FracAtlas AP50 |
|---|---|---|---|
| Fracture prior − YOLO11n | +0.38 (3) | −0.80 (1) | **+3.01 (5), p = 0.013** |
| Integrated − YOLO11n | +0.87 (4) | +0.42 (3) | **+3.95 (5), p = 0.004** |
| Integrated − ECR-Frac | −0.28 (2) | **−0.79 (0), p = 0.002** | +3.74 (4) |
| Integrated − fracture prior | +0.49 (4) | **+1.22 (5), p = 0.003** | +0.94 (3) |
| ECR-Frac − YOLO11n (S18) | **+1.15 (4), p = 0.032** | **+1.21 (5), p = 0.027** | +0.21 (2) |

## 3. What the results say

* **ECR-Frac is the consistent gain.** It improves box quality on the official split (mAP50-95 +1.21 in all 5 seeds),
  lowers the seed spread, raises corrupted-image mAP50-95 by about 15–20 points, and keeps the deployed model a plain
  YOLO11n.
* **The fracture prior trades box precision for cross-dataset transfer.** It raises FracAtlas AP50 by half (6.2 → 9.2)
  in every seed, but lowers official-split mAP50-95 (−0.8) and fracture-class mAP50-95 (−1.0, all 5 seeds). The
  box-style difference measured in S15–S16 is reduced by the harmonisation but not removed.
* **The two do not stack on HBFMID.** On top of the fracture prior, ECR-Frac still adds (+1.22 mAP50-95, 5 of 5),
  but the prior removes ECR-Frac's own mAP50-95 gain. The integrated model is the best all-round model (best FracAtlas,
  best last-20 mAP50-95, best recall, robust), but it fails the pre-registered rules, so it is not the main method.
* On the grouped folds the integrated method is above YOLO11n but not above either single component (values kept in
  the local results folder).

## 4. How the paper is now built

* **Method:** ECR-Frac: evidence-conditioned region/context consistency training for fracture detection (training-only;
  zero inference cost).
* **Main result:** official split, 5 seeds, COCO-pretrained regime: 91.9 / 51.6 vs YOLO11n 90.7 / 50.4.
* **Comparison:** LiteFracNet, our re-implementation under the same protocol (89.4 / 50.4), next to its published number.
* **Still missing for a defensible method paper** (Stage 3):
  1. The same-protocol comparison with LiteFracNet, which was trained from scratch: ECR-Frac from scratch, 5 seeds.
  2. "Each component shows its own gain" inside ECR-Frac: its ablation models (corruption augmentation alone,
     uniform consistency, degradation-predictor competitor) have only seeds 0–2; seeds 3–4 complete 5 paired seeds.
* **Generalisation:** the fracture-prior variant as a reported deployment option (FracAtlas +3–4 AP50), with its cost
  stated.

## 5. ECR-Frac ablation so far (seeds 0–2, COCO-pretrained, official split)

| Model | What it adds | mAP50 | mAP50-95 |
|---|---|---|---|
| YOLO11n | — | 91.27 | 50.67 |
| ECR-B01 | corruption augmentation | 91.18 | 51.09 |
| ECR-B03 | + uniform clean-vs-corrupted consistency | 90.41 | 50.69 |
| ECR-B04 | corruption augmentation + training-only degradation predictor (PDAD-style competitor) | 91.92 | 51.27 |
| **ECR-Frac** | + region/context corruption and evidence-conditioned weighting | **92.27** | **51.45** |

The step from uniform consistency to ECR-Frac (+1.9 / +0.8) is the novel part; ECR-Frac's margin over the
PDAD-style competitor is small (+0.35 / +0.18) with 3 seeds, so seeds 3–4 are needed before claiming it.

## 6. Stage 3 (three notebooks, can run in parallel)

| Notebook | Runs | Time (T4) |
|---|---|---|
| `notebooks/stage3_A_ecr_scratch_s012.ipynb` | `ECR_M_ecr_frac_scratch` seeds 0–2 (new config: our from-scratch YOLO11n recipe + ECR-Frac) | about 6 h |
| `notebooks/stage3_B_ecr_scratch_s34.ipynb` | `ECR_M_ecr_frac_scratch` seeds 3–4 | about 4 h |
| `notebooks/stage3_C_ecr_ablation_s34.ipynb` | `ECR_B01`, `ECR_B03`, `ECR_B04` seeds 3 and 4 | about 5.5 h |

Inputs: `nithoukhan2/hbfmid` and `nithoukhan/fracatlasfigshare` only (no weights dataset).

## 7. Rules for Stage 3 (fixed now, before any result)

1. **Scratch regime:** ECR-Frac from scratch (5 seeds) vs our from-scratch YOLO11n (5 runs, 90.79 / 50.43): mean gain
   ≥ +0.8 mAP50 and ≥ +0.5 mAP50-95 → the method holds in both regimes. Above our LiteFracNet re-implementation
   (89.44 / 50.44) in both metrics → same-protocol SOTA claim.
2. **Components** (pretrained regime, 5 paired seeds, official split): ECR-Frac − ECR-B03 (the region/context and
   evidence-weighting step) and ECR-Frac − ECR-B01 (the consistency step) each positive in mean mAP50 and mAP50-95,
   positive in ≥ 4 of 5 seeds for at least one metric. ECR-Frac vs ECR-B04 reported as a comparison with a recent
   competitor; "better than the PDAD-style competitor" is claimed only if positive in both metrics.
