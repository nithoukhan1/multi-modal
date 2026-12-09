# S19 — Stage 2 results: ECR-Frac and the fracture-prior start on the grouped folds; Stage 2c plan

Date: 2026-12-09. Plan and rule: `experiments/S18_STAGE1_RESULTS_REPORT.md` section 5, `notes/23_STAGE2_KAGGLE_GUIDE.md`.
Runs: 10 Kaggle runs from notebooks `stage2_A_ecr_cv` and `stage2_B_fprior_cv`, all on commit 8840543.

## 0. Short answer

| Component | Grouped-fold rule (notes/19: mean gain positive in mAP50 and mAP50-95, positive in ≥ 4 of 5 folds) | Official split | Verdict |
|---|---|---|---|
| ECR-Frac (evidence-conditioned region/context consistency) | **Pass** (4 of 5 folds in both metrics) | +1.15 / +1.21, 5 seeds (S18) | **Kept** |
| Fracture-prior start (YOLO11n trained first on GRAZPEDWRI-DX fracture boxes, box-style harmonised, instead of COCO) | **Pass** (4 of 5 folds in both metrics) | not yet run with this recipe | **Kept, pending the official-split check** (Stage 2c-B) |

Both components pass. They behave differently: ECR-Frac's gain is clearest on the official split; the fracture prior's
gain is the more stable one on the grouped folds (it also survives averaging over the last 20 epochs, which ECR-Frac's
does not) and it is the component that raised FracAtlas zero-shot AP50 2–3× in S15–S17. Per-fold numbers stay in the
local results folder.

Next: **Stage 2c**, the integrated method (ECR-Frac trained from the fracture-prior weights) and the official-split runs
that complete the ablation table.

## 1. Integrity

All 10 runs: commit 8840543, Ultralytics 8.4.220, Tesla T4, mixed precision, 200 epochs, seed 0, folds 0–4 as
planned. The fracture-prior runs loaded `PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt` from the Kaggle input
`nithoukhan/pre-grazpedwri-fracture-harmonised`.

## 2. Caveats

* One seed per fold: fold-to-fold differences are large, so neither component is significant on the grouped folds
  alone (paired t-test p = 0.09–0.28). The decision uses the pre-registered rule, as fixed before the runs.
* The best checkpoint of every model on the grouped folds is reached early (often before epoch 120 of 200), so the
  result depends partly on checkpoint selection; the last-20-epoch average is reported next to it.

## 3. The integrated method

**ECR-Frac + fracture prior** (config `configs/ECR_FP_ecr_frac_fprior.yaml`): YOLO11n initialised from the fracture-prior
weights, then trained on HBFMID with ECR-Frac's evidence-conditioned region/context consistency loss. It differs from
`ECR_M_ecr_frac` only in the starting weights and from `FP_M1c_yolo11n_flat` only in the training loss. At inference it
is a plain YOLO11n (2.6 M parameters).

Ablation table this completes (each cell = 5 seeds on the official split, and 5 grouped folds):

| Model | COCO start | Fracture-prior start |
|---|---|---|
| YOLO11n | done (S18) | 2b done; **2c-B official** |
| + ECR-Frac | done (S18, 2a) | **2c-A grouped folds, 2c-C official** |

## 4. Stage 2c notebooks (can run in parallel)

| Notebook | Runs | Time (T4) |
|---|---|---|
| `notebooks/stage2c_A_combined_cv.ipynb` | `ECR_FP_ecr_frac_fprior` seed 0, grouped folds 0–4 | about 6.5 h |
| `notebooks/stage2c_B_fprior_official.ipynb` | `FP_M1c_yolo11n_flat` seeds 0–4, official split (+ FracAtlas, robustness) | about 3.5 h |
| `notebooks/stage2c_C_combined_official.ipynb` | `ECR_FP_ecr_frac_fprior` seeds 0–4, official split (+ FracAtlas, robustness) | about 6.5 h |

All three need the weights input `nithoukhan/pre-grazpedwri-fracture-harmonised`, plus `nithoukhan2/hbfmid` and
`nithoukhan/fracatlasfigshare`. Dry run (1 epoch) passed for A and C locally.

## 5. Rules for Stage 2c (fixed now, before any result)

1. **Fracture prior alone, official split** (notes/19, third clause): mean of `FP_M1c_yolo11n_flat` seeds 0–4 not below
   the COCO-pretrained YOLO11n (90.74 / 50.40) in either metric by more than one paired SD.
2. **Integrated method vs baseline, official split**: paired gain over YOLO11n (same seeds) ≥ +0.8 mAP50 and
   ≥ +0.5 mAP50-95, mAP50 positive in ≥ 4 of 5 seeds (the rule ECR-Frac passed).
3. **Each component adds** (both data views): the integrated method's mean is above ECR-Frac alone and above the
   fracture prior alone in both mAP50 and mAP50-95 on the grouped folds, and not below either on the official split.
4. **Generalisation**: FracAtlas zero-shot AP50 of the integrated method above ECR-Frac alone in ≥ 4 of 5 seeds.

If 1–4 hold, the integrated method is the paper's method. If 3 fails for one component, the paper uses the better
single-component model and reports the other as a studied variant.
