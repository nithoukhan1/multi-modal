# 23 — Stage 2: two parallel Kaggle notebooks (step-wise guide)

Date: 2026-12-09. Approved by the user: "proceed for stage and guide me stepwise with explanation". Background and rules:
`experiments/S18_STAGE1_RESULTS_REPORT.md`, section 5.

## 1. Why these two notebooks

| Notebook | What it trains | Why it matters | Time (T4) |
|---|---|---|---|
| `notebooks/stage2_A_ecr_cv.ipynb` | ECR-Frac (evidence-conditioned region/context consistency), seed 0, on grouped folds 0–4 | ECR-Frac beat YOLO11n on the official split (+1.15 / +1.21, 5 seeds). This checks that the gain also holds when each fold validates on images from source images the model never trained on. If it holds, ECR-Frac is a defensible core of the method | about 6.5 h |
| `notebooks/stage2_B_fprior_cv.ipynb` | YOLO11n started from the fracture-prior weights (GRAZPEDWRI-DX fracture boxes, box-style harmonised) instead of COCO, same 200-epoch recipe, on folds 0–4 | ECR-Frac did not change FracAtlas; the fracture prior did (×2–3 in S15–S17). This checks whether a fracture-domain start also helps on the grouped folds. If yes, it becomes the second component of the integrated method | about 3.5 h |

Both are compared fold by fold with the Stage 1c baseline (COCO-pretrained YOLO11n, seed 0, same folds).

Rule (fixed before any result, notes/19): a component is kept if its mean gain over the baseline is positive in both
mAP50 and mAP50-95 and positive in at least 4 of the 5 folds.

## 2. Step-wise Kaggle guide

**Step 0 — what you need.** The two HBFMID inputs you already used (`nithoukhan2/hbfmid`,
`nithoukhan/fracatlasfigshare`) and, for notebook B only, your weights dataset
`nithoukhan/pre-grazpedwri-fracture-harmonised` (the one used for the M1c runs; it holds
`PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt`). Nothing to upload; the code comes from GitHub.

**Step 1 — notebook A (ECR-Frac on the grouped folds).**
1. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook* → upload `notebooks/stage2_A_ecr_cv.ipynb`.
2. Right panel → *Add Input* → add `nithoukhan2/hbfmid` and `nithoukhan/fracatlasfigshare`.
3. *Settings* → *Accelerator* → **GPU T4 x1**; *Internet* → **On**.
4. Do not edit any cell. *Save Version* → **Save & Run All (Commit)** → *Save*. Commit mode keeps running after you
   close the browser and keeps the Output.

**Step 2 — notebook B (fracture-prior start on the grouped folds).**
1. Import `notebooks/stage2_B_fprior_cv.ipynb` as in Step 1.
2. *Add Input* → add `nithoukhan2/hbfmid` and `nithoukhan/fracatlasfigshare`.
3. *Add Input* again → in the search box choose **Your Work** (or *Datasets* → *Your Datasets*) → find
   **pre-grazpedwri-fracture-harmonised** → click **+** (Add). In the right panel's *Input* list you should now see
   three items; expanding the weights one shows `PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt`.
   *Why:* the notebook searches every input for this exact file name and starts training from it. If the file is not
   there, the notebook stops within a few minutes with "weights '…_best.pt' not found".
   If the file shows as `.zip` instead of `.pt`, it was renamed by the browser earlier: rename it back to `.pt` and
   upload a new version of the dataset.
4. Settings as in Step 1 (GPU T4 x1, Internet On), then *Save & Run All (Commit)*.

Both can run at the same time if Kaggle allows two GPU sessions; otherwise start B when A finishes. Total about
10 GPU-hours of the 30 per week. Each notebook skips a run that could not finish within the 12-hour session limit and
lists it at the end.

**Step 3 — while they run.** In the first minutes each notebook checks the GPU, the data, the code (unit tests) and,
for B, the weights file. If it stops early, open the version's log and send me the last red error lines.

**Step 4 — when they finish.** Open each version → *Output* → download every `<RUN_ID>_report.zip`:
* A: `ECR_M_ecr_frac_s0_f0_report.zip` … `_f4_report.zip` (5 files)
* B: `FP_M1c_yolo11n_flat_s0_f0_report.zip` … `_f4_report.zip` (5 files)

Put them in `multi-modal\results\` and tell me. Keep the notebook versions (their `weights/` folders hold the models).

**Step 5 — what I do with them.** Check integrity, compare each fold with the Stage 1c baseline, apply the rule in
section 1, and write report S19 with the decision on the integrated method (Stage 2c: ECR-Frac trained from the
fracture-prior weights, if both pass).
