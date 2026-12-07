# 20 — FracPrior-YOLO (Fracture-Prior YOLO): M2 and M3 design, and the parallel screening plan

Date: 2026-12-07. Requested by the user: build M2 and M3 now and run them on Kaggle in parallel with M1c, instead of
waiting for M1c's result.

## 1. How each module is screened

Each module is first tested **alone on top of the baseline YOLO11n** (from scratch, 300 epochs, LiteFracNet protocol),
3 seeds, paired with the same-seed `B2_yolo11n_scratch` run. This isolates every module's own gain (the user's
requirement) and lets the three run at the same time. Modules that pass are then combined in the order M1c → +M2 → +M3,
and the combined model goes to grouped 5-fold cross-validation and 5 seeds on the official split.

Module rule (unchanged, pre-registered): mean gain over the same-seed baseline positive in both mAP50 and mAP50-95.

## 2. M1c — fracture-prior pretraining with box-style harmonisation (`FP_M1c_yolo11n_scratch`)

GRAZPEDWRI-DX fracture boxes enlarged ×1.33 (width) and ×1.19 (height) before pretraining (`experiments/S16`). Check
after pretraining: on HBFMID **training** images the pretrained model's boxes are now 0.97 × 0.96 of HBFMID's size
(before harmonisation 0.75 × 0.84); zero-shot AP at IoU 0.75 0.2 → 1.3, median IoU 0.52 → 0.59. Held-out GRAZPEDWRI-DX
(enlarged boxes): mAP50 92.6, mAP50-95 55.5.

## 3. M2 — subtle-fracture scale path (`FP_M2_yolo11n_scratch`)

* Targets weakness W1: fractures smaller than 64 px are missed in 21 % of cases versus 6 % for larger ones; 9 of 16
  misses had a correct box with too low a score (notes/19).
* Design: a fourth detection level at stride 4 (160 × 160 cells at 640 px). The neck continues the top-down path one
  step further to the stride-4 backbone feature (layer 2), then returns bottom-up through P3, P4 and P5 as in YOLO11
  (`configs/models/yolo11n-p2.yaml`). The task-aligned assigner then gives small fractures anchors at stride 4.
* Cost: 2.67 M parameters vs 2.59 M (+2.9 %); slower training because of the 160 × 160 level.
* Differs from FracEdge-YOLO M2 (stopped 2026-12-04), which injected stride-4 detail into P3 without a stride-4
  detection level.

## 4. M3 — noise-aware box learning (`FP_M3_yolo11n_scratch`)

* Targets weakness W2: loose boxes and random 5–7 px edge disagreement (notes/19, S13), i.e. label noise on the edges.
* YOLO11 predicts each edge as a distribution over 16 bins and trains it with Distribution Focal Loss, whose target is
  a two-bin spike at the labelled edge (every label treated as exact).
* M3 trains each edge towards a discretised Gaussian centred on the labelled edge with
  σ = max(0.05 × box side / stride, 0.5 bin): an annotation-noise prior proportional to the box side
  (`src/mf_yolo/noise_box.py`). CIoU term, architecture and inference are unchanged.
* At initialisation the loss magnitude equals YOLO11's (4.138 vs 4.137 on a test batch), so the balance of loss terms
  is unchanged (the FracEdge-YOLO version 1 problem).
* rel = 0.05 and min_sigma = 0.5 are fixed a priori, not tuned on validation.
* Novelty check still to do before writing: Gaussian / soft label-distribution targets for box regression exist in the
  general detection literature; the contribution claimed must be the noise prior tied to measured annotation
  variability in a fracture dataset, within the integrated method.

## 5. Runs and cost (Kaggle T4)

| Run | Seeds | Time per run |
|---|---|---|
| `FP_M1c_yolo11n_scratch` | 0, 1, 2 | ≈ 1 h |
| `FP_M2_yolo11n_scratch` | 0, 1, 2 | ≈ 1.3–1.6 h (stride-4 level) |
| `FP_M3_yolo11n_scratch` | 0, 1, 2 | ≈ 1 h |

About 10–11 GPU-hours in total; Kaggle runs up to a few sessions at once, so it fits one to two days.
