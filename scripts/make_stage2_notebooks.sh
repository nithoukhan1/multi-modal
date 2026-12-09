#!/bin/sh
# Writes the two Stage 2 cross-validation notebooks (experiments/S18_STAGE1_RESULTS_REPORT.md, section 5).
set -e
G=scripts/make_kaggle_notebook.py
python $G notebooks/stage2_A_ecr_cv.ipynb \
  --runs "configs/ECR_M_ecr_frac.yaml:0:0,configs/ECR_M_ecr_frac.yaml:0:1,configs/ECR_M_ecr_frac.yaml:0:2,configs/ECR_M_ecr_frac.yaml:0:3,configs/ECR_M_ecr_frac.yaml:0:4" \
  --title "Stage 2a: ECR-Frac on the grouped 5 folds" \
  --notes "ECR-Frac (evidence-conditioned region/context consistency) trained 5 times, each time validating on a different grouped fold; compared fold by fold with the YOLO11n baseline of Stage 1c. Module rule (notes/19): mean gain positive in mAP50 and mAP50-95, positive in at least 4 of 5 folds. Expected time about 6.5 h. Details: experiments/S18_STAGE1_RESULTS_REPORT.md."
python $G notebooks/stage2_B_fprior_cv.ipynb \
  --runs "configs/FP_M1c_yolo11n_flat.yaml:0:0,configs/FP_M1c_yolo11n_flat.yaml:0:1,configs/FP_M1c_yolo11n_flat.yaml:0:2,configs/FP_M1c_yolo11n_flat.yaml:0:3,configs/FP_M1c_yolo11n_flat.yaml:0:4" \
  --title "Stage 2b: fracture-prior pretraining on the grouped 5 folds" \
  --notes "YOLO11n started from the fracture-prior weights (GRAZPEDWRI-DX fracture boxes, box-style harmonised) instead of COCO, same 200-epoch recipe; compared fold by fold with the Stage 1c baseline. Needs the input dataset that holds PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt. Expected time about 3.5 h. Details: experiments/S18_STAGE1_RESULTS_REPORT.md."
