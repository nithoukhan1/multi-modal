# 29 — Baseline runs for the comparison table: YOLOv8n, YOLOv10n, YOLO12n, RT-DETR-L (plan and Kaggle guide)

Date: 2026-12-12. You asked to prepare the missing baselines while the image-size notebooks (`notes/28`) run.

## 1. When to start: after the image-size result
All models in the comparison table must use the same image size. The baselines are prepared at 640. If the image-size
study keeps 640, start them as they are. If a larger size wins, they have to be rebuilt at that size first (about 1.6
times the GPU time at 800, 2.3 times at 960), and runs already made at 640 would not fit the table. The study takes
about 7 hours when both notebooks run together, so waiting costs little.

## 2. What exists and what is missing (official split, COCO start, 200 epochs)

| Model | Parameters | Exists | Prepared here |
|---|---|---|---|
| YOLO11n | 2.6 M | 5 seeds (robustness scores for seeds 3 and 4 only) | – |
| YOLOv8n | 3.0 M | seed 0 (no robustness scores) | seeds 0–4 |
| YOLOv10n | 2.3 M | none (1 seed from scratch) | seeds 0–4 |
| YOLO12n | 2.6 M | none (1 seed from scratch) | seeds 0–4 |
| RT-DETR-L | 32 M | none | seeds 0–2 |
| LiteFracNet, our re-implementation | 2.4 M | 3 seeds, from scratch (no public COCO weights) | – |

Settings are those of YOLO11n: 200 epochs, 640 px, batch 16, SGD 0.01, same augmentation (checked by a unit test).

**RT-DETR exceptions.**
* *Size:* RT-DETR-L is the smallest RT-DETR with COCO weights in our pinned Ultralytics version. It is about 12 times
  larger than YOLO11n, so it is a reference from another detector family, not a like-for-like competitor. It may score
  higher than our model; the table must then show its size and cost next to the score.
* *Optimizer:* SGD at 0.01 is the YOLO recipe. RT-DETR uses its own published recipe (AdamW, learning rate 0.0001,
  weight decay 0.0001). Everything else is identical. The paper must state this exception.
* *Seeds:* 3 instead of 5 because of cost, as for LiteFracNet. Seeds 3 and 4 can be added later.
* *Not testable locally:* mixed-precision training at batch 16 (estimated 12 GB of the T4's 15 GB). The Ultralytics
  documentation warns of possible numerical errors (NaN) for RT-DETR in this mode. If notebook C fails early, send the last
  error lines; I will switch RT-DETR to full precision or a smaller batch and record the exception.
* *Repeatability:* one RT-DETR operation has no deterministic GPU version, so a repeated seed can differ slightly.

## 3. Notebooks and cost

| Notebook | Runs | GPU-hours |
|---|---|---|
| `notebooks/base_A_yolov8n_yolov10n.ipynb` | YOLOv8n and YOLOv10n, 5 seeds each | about 7 |
| `notebooks/base_B_yolo12n.ipynb` | YOLO12n, 5 seeds | about 5 |
| `notebooks/base_C_rtdetr_s01.ipynb` | RT-DETR-L, seeds 0 and 1 | about 8 to 11 |
| `notebooks/base_D_rtdetr_s2.ipynb` | RT-DETR-L, seed 2 | about 4 to 8 |

The YOLO times come from our earlier Kaggle runs. The RT-DETR time is an estimate from its speed relative to YOLO11n on
the local GPU (about 7 to 14 times slower per image) and may be off; notebook C skips its second run if it would
pass Kaggle's 12-hour limit.

**Weekly quota (about 30 GPU-hours; check yours on Kaggle):**
* This week: image-size study (about 15) + notebooks A and B (about 12) = about 27.
* Next week: notebooks C and D (about 12 to 20).

## 4. Kaggle guide
Do this for each notebook, after the image-size verdict:
1. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook* → upload the notebook.
2. *Add Input* → `nithoukhan2/hbfmid` and `nithoukhan/fracatlasfigshare`.
3. *Settings* → Accelerator **GPU T4 x1**, Internet **On** (the COCO weights are downloaded automatically).
4. Do not edit any cell. *Save Version* → **Save & Run All (Commit)**.
5. When it finishes: *Output* → download every `…_report.zip` into `multi-modal\results\` and tell me.
   * A: `B1_yolov8n_flat_s0` … `_s4`, `B4_yolov10n_flat_s0` … `_s4`; B: `B5_yolo12n_flat_s0` … `_s4`
   * C: `B6_rtdetr_l_s0`, `_s1`; D: `B6_rtdetr_l_s2`
6. If the last cell lists runs under "NOT RUN because of the time limit", send the others first.

**One thing to check in your old Kaggle outputs:** if the weights `B2_yolo11n_flat_s0_best.pt`, `_s1_best.pt` and
`_s2_best.pt` are still in the Output of the first YOLO11n notebooks, keep them. YOLO11n's robustness then needs only
a few minutes of evaluation per seed instead of new training.

## 5. How the results are used
Every model gets mAP50, mAP50-95, robustness on degraded images and FracAtlas AP50 on the same images. The comparison
with ECR-Frac is paired by seed. A model is called better only where the paired difference supports it; a baseline that
scores higher than ours is reported as such.
