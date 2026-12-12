#!/bin/sh
# Writes the baseline notebooks (notes/29): COCO start, official split, 200 epochs, 640 px, as YOLO11n.
set -e
G=scripts/make_kaggle_notebook.py
seeds() { c=$1; shift; o=""; for s in "$@"; do o="$o,configs/$c.yaml:$s"; done; echo "${o#,}"; }
N="Same data, start (COCO), epochs, image size, batch and augmentation as YOLO11n. Start only after the image-size study is decided (notes/29)."
python $G notebooks/base_A_yolov8n_yolov10n.ipynb --runs "$(seeds B1_yolov8n_flat 0 1 2 3 4),$(seeds B4_yolov10n_flat 0 1 2 3 4)" \
  --title "Baselines A: YOLOv8n and YOLOv10n, official split, 5 seeds each" --notes "$N 10 runs, about 7 hours."
python $G notebooks/base_B_yolo12n.ipynb --runs "$(seeds B5_yolo12n_flat 0 1 2 3 4)" \
  --title "Baselines B: YOLO12n, official split, 5 seeds" --notes "$N 5 runs, about 5 hours."
python $G notebooks/base_C_rtdetr_s01.ipynb --runs "$(seeds B6_rtdetr_l 0 1)" \
  --title "Baselines C: RT-DETR-L, official split, seeds 0 and 1" --notes "$N The optimizer is RT-DETR's own (AdamW, 1e-4). 2 runs, roughly 4 to 8 hours each; if the second would pass the 12-hour limit it is skipped and reported."
python $G notebooks/base_D_rtdetr_s2.ipynb --runs "$(seeds B6_rtdetr_l 2)" \
  --title "Baselines D: RT-DETR-L, official split, seed 2" --notes "$N The optimizer is RT-DETR's own (AdamW, 1e-4). 1 run, roughly 4 to 8 hours."
