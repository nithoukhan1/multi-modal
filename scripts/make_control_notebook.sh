#!/bin/sh
# Writes the control notebook of experiments/S24: fracture-prior start + plain corruption augmentation, 5 seeds.
set -e
F=configs/FP_B01_yolo11n_corruptaug_fprior.yaml
python scripts/make_kaggle_notebook.py notebooks/control_fprior_corruptaug.ipynb \
  --runs "$F:0,$F:1,$F:2,$F:3,$F:4" \
  --title "Control: fracture-prior start + plain corruption augmentation, 5 seeds" \
  --notes "Official split, 200 epochs, 640 px. Paired by seed with the full model (ECR-Frac + fracture prior). Needs the input dataset that holds PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt. Expected time about 4 h. Rule: experiments/S24."
