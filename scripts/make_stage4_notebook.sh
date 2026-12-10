#!/bin/sh
# Writes the Stage 4 notebook: ECR-D, the final pre-registered method attempt (notes/26_STAGE4_ECR_D_PLAN_AND_GUIDE.md).
set -e
D=configs/ECR_D_ecr_frac_degpred.yaml
python scripts/make_kaggle_notebook.py notebooks/stage4_ecr_d.ipynb \
  --runs "$D:0,$D:1,$D:2,$D:3,$D:4" \
  --title "Stage 4: ECR-D (ECR-Frac + degradation predictor), official split, 5 seeds" \
  --notes "ECR-Frac (evidence-conditioned region/context consistency) with a training-only degradation predictor on both views, supervised by ECR-Frac's own corruption labels. COCO-pretrained, 200 epochs, seeds 0-4 (paired with YOLO11n, ECR-Frac and ECR-B04). Final pre-registered attempt; rules in notes/26. Expected time about 6.5 h."
