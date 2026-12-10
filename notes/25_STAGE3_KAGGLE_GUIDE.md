# 25 — Stage 3: ECR-Frac from scratch and its component ablation (step-wise Kaggle guide)

Date: 2026-12-10. Why and rules: `experiments/S20_STAGE2C_RESULTS_REPORT.md`, sections 4, 6 and 7.

## 1. The three notebooks

| Notebook | What it trains | Why it matters | Time (T4) |
|---|---|---|---|
| `stage3_A_ecr_scratch_s012.ipynb` | ECR-Frac from scratch, 300 epochs, seeds 0–2 | LiteFracNet was trained from scratch; this puts ECR-Frac in exactly the same protocol as LiteFracNet and our scratch YOLO11n | about 6 h |
| `stage3_B_ecr_scratch_s34.ipynb` | ECR-Frac from scratch, seeds 3–4 | Completes 5 seeds (the paper's standard) | about 4 h |
| `stage3_C_ecr_ablation_s34.ipynb` | ECR-B01 (corruption augmentation), ECR-B03 (uniform consistency), ECR-B04 (degradation predictor, PDAD-style competitor), seeds 3 and 4 | Completes the 5-seed ablation that shows each ECR-Frac component's own gain | about 5.5 h |

## 2. Steps (the same for all three)

1. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook* → upload the notebook from `multi-modal\notebooks\`.
2. *Add Input* → `nithoukhan2/hbfmid` and `nithoukhan/fracatlasfigshare` (no weights dataset needed in Stage 3).
3. *Settings* → **GPU T4 x1**, *Internet* **On**. Do not edit any cell → *Save Version* → **Save & Run All (Commit)**.

Total about 15.5 GPU-hours (of 30 per week). If only two sessions can run at once, start A and C first, then B.
If a notebook stops early, send the last red error lines.

## 3. What to send back

12 files into `multi-modal\results\`:
* A: `ECR_M_ecr_frac_scratch_s0_report.zip`, `_s1_`, `_s2_`
* B: `ECR_M_ecr_frac_scratch_s3_report.zip`, `_s4_`
* C: `ECR_B01_yolo11n_corruptaug_s3/s4`, `ECR_B03_uniform_consistency_s3/s4`, `ECR_B04_degradation_predictor_s3/s4`
  (`_report.zip` each)

I then apply the Stage 3 rules and write S21 with the final method results table for the manuscript.
