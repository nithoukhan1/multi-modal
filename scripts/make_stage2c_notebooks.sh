#!/bin/sh
# Writes the three Stage 2c notebooks: the integrated method (ECR-Frac from the fracture-prior weights) and the
# official-split runs that complete the ablation (experiments/S19_STAGE2_RESULTS_REPORT.md, section 4).
set -e
G=scripts/make_kaggle_notebook.py
E=configs/ECR_FP_ecr_frac_fprior.yaml
F=configs/FP_M1c_yolo11n_flat.yaml
python $G notebooks/stage2c_A_combined_cv.ipynb \
  --runs "$E:0:0,$E:0:1,$E:0:2,$E:0:3,$E:0:4" \
  --title "Stage 2c-A: integrated method (ECR-Frac + fracture prior) on the grouped 5 folds" \
  --notes "ECR-Frac (evidence-conditioned region/context consistency) trained from the fracture-prior weights instead of COCO, on grouped folds 0-4. Compared fold by fold with ECR-Frac alone and with the fracture prior alone (Stage 2). Needs the input dataset that holds PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt. Expected time about 6.5 h. Details: experiments/S19_STAGE2_RESULTS_REPORT.md."
python $G notebooks/stage2c_B_fprior_official.ipynb \
  --runs "$F:0,$F:1,$F:2,$F:3,$F:4" \
  --title "Stage 2c-B: fracture-prior start on the official split, 5 seeds" \
  --notes "YOLO11n started from the fracture-prior weights instead of COCO, same 200-epoch recipe, official split, seeds 0-4 (paired with the 5 COCO-pretrained YOLO11n runs). Also evaluates FracAtlas zero-shot and robustness. Needs the input dataset that holds PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt. Expected time about 3.5 h. Details: experiments/S19_STAGE2_RESULTS_REPORT.md."
python $G notebooks/stage2c_C_combined_official.ipynb \
  --runs "$E:0,$E:1,$E:2,$E:3,$E:4" \
  --title "Stage 2c-C: integrated method on the official split, 5 seeds" \
  --notes "ECR-Frac trained from the fracture-prior weights, official split, seeds 0-4 (paired with YOLO11n, ECR-Frac and the fracture prior alone). Also evaluates FracAtlas zero-shot and robustness. Needs the input dataset that holds PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt. Expected time about 6.5 h. Details: experiments/S19_STAGE2_RESULTS_REPORT.md."
