#!/bin/sh
# Writes the three Stage 3 notebooks (experiments/S20_STAGE2C_RESULTS_REPORT.md, section 6).
set -e
G=scripts/make_kaggle_notebook.py
S=configs/ECR_M_ecr_frac_scratch.yaml
python $G notebooks/stage3_A_ecr_scratch_s012.ipynb \
  --runs "$S:0,$S:1,$S:2" \
  --title "Stage 3-A: ECR-Frac from scratch (LiteFracNet's protocol), seeds 0-2" \
  --notes "ECR-Frac (evidence-conditioned region/context consistency) trained from scratch for 300 epochs, exactly like our from-scratch YOLO11n and our LiteFracNet re-implementation. Gives the same-protocol comparison with LiteFracNet. Expected time about 6 h. Details: experiments/S20_STAGE2C_RESULTS_REPORT.md."
python $G notebooks/stage3_B_ecr_scratch_s34.ipynb \
  --runs "$S:3,$S:4" \
  --title "Stage 3-B: ECR-Frac from scratch (LiteFracNet's protocol), seeds 3-4" \
  --notes "Seeds 3 and 4 of the from-scratch ECR-Frac runs (5 seeds in total with Stage 3-A). Expected time about 4 h. Details: experiments/S20_STAGE2C_RESULTS_REPORT.md."
python $G notebooks/stage3_C_ecr_ablation_s34.ipynb \
  --runs "configs/ECR_B01_yolo11n_corruptaug.yaml:3,configs/ECR_B03_uniform_consistency.yaml:3,configs/ECR_B04_degradation_predictor.yaml:3,configs/ECR_B01_yolo11n_corruptaug.yaml:4,configs/ECR_B03_uniform_consistency.yaml:4,configs/ECR_B04_degradation_predictor.yaml:4" \
  --title "Stage 3-C: ECR-Frac component ablation, seeds 3-4" \
  --notes "Seeds 3 and 4 of the three ECR-Frac ablation models (seeds 0-2 exist): corruption augmentation alone (B01), uniform clean-vs-corrupted consistency (B03), and a training-only degradation predictor (B04, PDAD-style competitor). With them every ECR-Frac component is compared over 5 paired seeds. Expected time about 5.5 h. Details: experiments/S20_STAGE2C_RESULTS_REPORT.md."
