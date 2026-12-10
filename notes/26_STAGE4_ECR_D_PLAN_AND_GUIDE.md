# 26 — Stage 4: ECR-D, the final pre-registered method attempt (design, rules, step-wise Kaggle guide)

Date: 2026-12-11. Your decision: "lets try B. if it doesn't succeed then we reconsider … because its important to beat
the SOTA for defending our method against sota to the reviewer." Background: `experiments/S21_STAGE3_RESULTS_REPORT.md`.

## 1. Why ECR-D

S21 showed two training-only signals that each beat YOLO11n with a COCO start:
* ECR-Frac (evidence-conditioned region/context consistency): 91.89 / 51.61, the most stable model and the best
  fracture-class mAP50-95 and precision, but only +0.14 / +0.50 over plain corruption augmentation;
* ECR-B04 (corruption augmentation + a training-only degradation predictor, after Gu & Chen 2026, PDAD):
  92.16 / 51.66.

They teach different things: ECR-Frac makes the predictions on a degraded view agree with the clean view (weighted by
where the fracture evidence was degraded); the degradation predictor makes the features encode which degradation is
present and how strong it is. ECR-D puts both into one model.

## 2. Design (code: `src/ecr_frac/consistency.py`, config `configs/ECR_D_ecr_frac_degpred.yaml`)

* Same two-view training as ECR-Frac: each image gets a corrupted view (fracture region, context, or whole image;
  blur / noise / contrast / low resolution; random strength).
* New: the degradation head of ECR-B04 (global pooling of P3–P5 neck features → small MLP) on **both views**: it must
  predict "none" for the clean view, and the corruption family and normalised strength for the corrupted view. The
  labels are the corruptions ECR-Frac itself drew, so nothing else changes (no extra augmentation).
* Loss: ECR-Frac's loss + 0.5 × (cross-entropy on both views + strength error on the corrupted view). The weight 0.5
  is ECR-B04's, fixed a priori, not tuned.
* The head is dropped at inference: the deployed model is a plain YOLO11n (2.6 M parameters, same speed).
* Everything else (data, 200 epochs, optimiser, seeds) is identical to ECR-Frac; the config differs only in
  `ecr.deg_alpha: 0.5`. 5 new unit tests (108 pass), including one that shows ECR-Frac's own random draws are unchanged.

## 3. Rules (fixed now, before any result; official split, COCO start, 5 paired seeds 0–4)

ECR-D becomes the paper's method only if **all three** hold:
1. **vs YOLO11n:** mean gain ≥ +0.8 mAP50 and ≥ +0.5 mAP50-95, mAP50 positive in ≥ 4 of 5 seeds.
2. **The degradation head adds (vs ECR-Frac):** mean gain positive in mAP50 and mAP50-95, positive in ≥ 4 of 5 seeds
   in at least one of them.
3. **The consistency adds / beats the PDAD-style competitor (vs ECR-B04):** mean gain positive in mAP50 and
   mAP50-95, positive in ≥ 4 of 5 seeds in at least one of them.

Reported in any case: vs corruption augmentation alone (ECR-B01), corrupted-image robustness, FracAtlas zero-shot.
If any rule fails, no further module is tried on HBFMID, and we reconsider the direction with you.

About SOTA: under our protocol the LiteFracNet re-implementation scores 89.44 / 50.44 (S18), below YOLO11n; any model
passing rule 1 beats it in the same protocol. Its published 93.46 mAP50 (single runs, unstated split, about 24
alternatives tried) is not reproducible here; the paper reports both, with the protocol difference stated.

## 4. Step-wise Kaggle guide

1. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook* → upload `notebooks/stage4_ecr_d.ipynb`.
2. *Add Input* → `nithoukhan2/hbfmid` and `nithoukhan/fracatlasfigshare` (no weights dataset needed).
3. *Settings* → **GPU T4 x1**, *Internet* **On**.
4. Do not edit any cell → *Save Version* → **Save & Run All (Commit)**. About 6.5 h (5 runs of about 1.3 h).
5. If it stops within the first minutes, send the last red error lines.
6. When it finishes: *Output* → download `ECR_D_ecr_frac_degpred_s0_report.zip` … `_s4_report.zip` (5 files) into
   `multi-modal\results\` and tell me. I then apply the rules above and write S22.
