#!/bin/sh
# Writes the control (S24) and the last ablation (S25) notebooks; both start from the fracture-prior weights, 5 seeds.
set -e
F=configs/FP_B01_yolo11n_corruptaug_fprior.yaml
python scripts/make_kaggle_notebook.py notebooks/control_fprior_corruptaug.ipynb \
  --runs "$F:0,$F:1,$F:2,$F:3,$F:4" \
  --title "Control: fracture-prior start + plain corruption augmentation, 5 seeds" \
  --notes "Official split, 200 epochs, 640 px. Paired by seed with the full model (ECR-Frac + fracture prior). Needs the input dataset that holds PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt. Expected time about 4 h. Rule: experiments/S24."
F=configs/FP_B03_uniform_consistency_fprior.yaml
python scripts/make_kaggle_notebook.py notebooks/ablation_fprior_uniform.ipynb \
  --runs "$F:0,$F:1,$F:2,$F:3,$F:4" \
  --title "Last ablation: fracture-prior start + uniform consistency, 5 seeds" \
  --notes "Official split, 200 epochs, 640 px. Paired by seed with the full model (ECR-Frac + fracture prior); tests whether the region/context conditioning itself matters. Needs the input dataset that holds PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt. Expected time about 6.5 h. Rule: experiments/S25."
