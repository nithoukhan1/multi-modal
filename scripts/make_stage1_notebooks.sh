#!/bin/sh
# Writes the three Stage 1 notebooks (notes/22_STAGE1_PLAN_AND_KAGGLE_GUIDE.md).
set -e
G=scripts/make_kaggle_notebook.py
python $G notebooks/stage1_A_litefracnet.ipynb \
  --runs "configs/LFN_litefracnet_scratch.yaml:0,configs/LFN_litefracnet_scratch.yaml:1,configs/LFN_litefracnet_scratch.yaml:2" \
  --title "Stage 1a: LiteFracNet re-implementation, from scratch, 3 seeds" \
  --notes "LiteFracNet (Chen, Wang & Lu 2026, Applied Sciences) rebuilt from the paper's equations and Figure 2 (no code was released), trained exactly like our from-scratch YOLO11n baseline (300 epochs, SGD). It tells us whether LiteFracNet's reported 93.46 mAP50 reproduces under our protocol. Expected time about 6 h. Details: notes/22_STAGE1_PLAN_AND_KAGGLE_GUIDE.md."
python $G notebooks/stage1_B_ecr_confirm.ipynb \
  --runs "configs/ECR_M_ecr_frac.yaml:3,configs/B2_yolo11n_flat.yaml:3,configs/ECR_M_ecr_frac.yaml:4,configs/B2_yolo11n_flat.yaml:4" \
  --title "Stage 1b: ECR-Frac confirmation, seeds 3 and 4 (with the paired baseline)" \
  --notes "ECR-Frac (evidence-conditioned region/context consistency) gave +1.0 mAP50 / +0.8 mAP50-95 over the COCO-pretrained YOLO11n in seeds 0-2. This notebook adds seeds 3 and 4 for both models, in pairs, so we have 5 paired seeds. Expected time about 4-4.5 h. Details: notes/22_STAGE1_PLAN_AND_KAGGLE_GUIDE.md."
python $G notebooks/stage1_C_cv_baseline.ipynb \
  --runs "configs/B2_yolo11n_flat.yaml:0:0,configs/B2_yolo11n_flat.yaml:0:1,configs/B2_yolo11n_flat.yaml:0:2,configs/B2_yolo11n_flat.yaml:0:3,configs/B2_yolo11n_flat.yaml:0:4" \
  --title "Stage 1c: grouped 5-fold cross-validation of the YOLO11n baseline" \
  --notes "The COCO-pretrained YOLO11n baseline trained 5 times, each time validating on a different fifth of all 1,539 images (folds keep every version of a source image together; configs/cv/hbfmid_grouped_5fold.csv). This is the reference for every later module decision. Expected time about 3-3.5 h. Details: notes/22_STAGE1_PLAN_AND_KAGGLE_GUIDE.md."
