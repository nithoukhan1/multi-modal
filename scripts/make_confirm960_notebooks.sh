#!/bin/sh
# Writes the two 960 px confirmation notebooks (experiments/S23): official split, seeds 0-2, YOLO11n and ECR-Frac.
set -e
E=configs/ECR_M_ecr_frac_img960.yaml Y=configs/B2_yolo11n_flat_img960.yaml
N="Official split, COCO start, 200 epochs, 960 px, batch 16, tested at 960. Pairs with the finished 640 px runs of the same seeds. Rules: experiments/S23."
python scripts/make_kaggle_notebook.py notebooks/conf960_A_ecr_frac.ipynb --runs "$E:0,$E:1,$E:2" \
  --title "960 px confirmation A: ECR-Frac (region/context consistency), seeds 0-2" --notes "$N 3 runs, about 8.5 hours."
python scripts/make_kaggle_notebook.py notebooks/conf960_B_yolo11n.ipynb --runs "$Y:0,$Y:1,$Y:2" \
  --title "960 px confirmation B: YOLO11n, seeds 0-2" --notes "$N 3 runs, about 4.5 hours."
