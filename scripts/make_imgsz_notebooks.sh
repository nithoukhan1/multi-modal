#!/bin/sh
# Writes the two image-size study notebooks (notes/28): YOLO11n and ECR-Frac at 640, 800, 960 on two tuning folds.
# Each notebook is complete for its fold, so a comparison is always between runs of the same session type.
set -e
Y=configs/B2_yolo11n_flat E=configs/ECR_M_ecr_frac
for F in 0 1; do
  L=$([ $F = 0 ] && echo A || echo B)
  python scripts/make_kaggle_notebook.py notebooks/imgsz_${L}_fold$F.ipynb \
    --runs "$Y.yaml:0:t$F,$E.yaml:0:t$F,${Y}_img800.yaml:0:t$F,${E}_img800.yaml:0:t$F,${Y}_img960.yaml:0:t$F,${E}_img960.yaml:0:t$F" \
    --title "Image-size study, notebook $L (tuning fold $F): 640, 800 and 960" \
    --notes "YOLO11n and ECR-Frac (region/context consistency) trained and tested at 640, 800 and 960 pixels. Only the official **training** images are used: four fifths to train, one fifth (fold $F) to compare sizes. COCO start, 200 epochs, seed 0. 6 runs, about 7 hours. Plan and guide: notes/28."
done
