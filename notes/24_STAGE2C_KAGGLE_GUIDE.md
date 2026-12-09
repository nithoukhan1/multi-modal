# 24 — Stage 2c: integrated method and ablation runs (step-wise Kaggle guide)

Date: 2026-12-09. Why and rules: `experiments/S19_STAGE2_RESULTS_REPORT.md`, sections 3–5.

## 1. The three notebooks

| Notebook | What it trains | Why it matters | Time (T4) |
|---|---|---|---|
| `stage2c_A_combined_cv.ipynb` | Integrated method (ECR-Frac trained from the fracture-prior weights), grouped folds 0–4 | Shows whether each component still adds on top of the other on new images (rule 3) | about 6.5 h |
| `stage2c_B_fprior_official.ipynb` | Fracture-prior start alone, official split, seeds 0–4 | Official-split check for the fracture prior (rule 1) and its row in the ablation table | about 3.5 h |
| `stage2c_C_combined_official.ipynb` | Integrated method, official split, seeds 0–4 | The paper's main result: gain over YOLO11n (rule 2), component check (rule 3), FracAtlas (rule 4) | about 6.5 h |

## 2. Steps (the same for all three)

1. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook* → upload the notebook from `multi-modal\notebooks\`.
2. *Add Input* → `nithoukhan2/hbfmid` and `nithoukhan/fracatlasfigshare`.
3. *Add Input* → filter **Your Work** (or *Datasets* → *Your Datasets*) → **pre-grazpedwri-fracture-harmonised** → **+**.
   The Input panel must list three items; the weights one holds `PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt`.
   All three notebooks start from this file; without it they stop within minutes ("weights not found").
4. *Settings* → **GPU T4 x1**, *Internet* **On**. Do not edit any cell → *Save Version* → **Save & Run All (Commit)**.

Total about 16.5 GPU-hours (of 30 per week). If Kaggle allows only two GPU sessions, start A and C first (the longest),
then B. If a notebook stops early, send the last red error lines.

## 3. What to send back

15 files into `multi-modal\results\`:
* A: `ECR_FP_ecr_frac_fprior_s0_f0_report.zip` … `_f4_report.zip`
* B: `FP_M1c_yolo11n_flat_s0_report.zip` … `_s4_report.zip`
* C: `ECR_FP_ecr_frac_fprior_s0_report.zip` … `_s4_report.zip`

I then apply rules 1–4 and write S20 with the decision on the paper's method and the full ablation table.
