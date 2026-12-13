# Glossary of short codes

**Rule (your instruction, 2026-11-30):** every code used in replies or documents is written together with its full name, e.g. "B2 (YOLO11n plain-head baseline)". This page lists every code used in the project.

## 1. Training runs (config files in `configs/`)

| Code | Full name | Config file |
|---|---|---|
| B1 | YOLOv8n plain-head baseline (standard 10 independent class scores) | `B1_yolov8n_flat.yaml` |
| B2 | YOLO11n plain-head baseline (main baseline) | `B2_yolo11n_flat.yaml` |
| B4 | YOLOv10n baseline | `B4_yolov10n_flat.yaml` |
| B5 | YOLO12n baseline | `B5_yolo12n_flat.yaml` |
| B6 | RT-DETR-L baseline (transformer detector) | `B6_rtdetr_l.yaml` |
| ECR-FP | Full model: ECR-Frac (region/context consistency) + fracture-prior start | `ECR_FP_ecr_frac_fprior.yaml` |
| FP_B03 | Ablation: fracture-prior start + uniform (whole-image) consistency | `FP_B03_uniform_consistency_fprior.yaml` |
| FP_B01 | Control: fracture-prior start + plain corruption augmentation | `FP_B01_yolo11n_corruptaug_fprior.yaml` |
| B3 | YOLO11s plain-head baseline (larger model) | `B3_yolo11s_flat.yaml` |
| M1 | MF-YOLO, morphology-factorized head (full method: fracture × group × pattern × displacement, logit adjustment, auxiliary losses) | `M1_mf_yolo11n.yaml` (also `M1_mf_yolov8n`, `M1_mf_yolo11s`) |
| R1 | Random-grouping control (same head shape as MF-YOLO, but classes shuffled between groups) | `R1_random_grouping.yaml` |
| H1 | Plain head + auxiliary group classifier (hierarchy supervision only) | `H1_flat_aux_group.yaml` |
| W1 | YOLO9000/WordTree-style tree-only head (no displacement factor, no logit adjustment, no auxiliary loss) | `W1_wordtree_style.yaml` |
| A1 | MF-YOLO without the shared fracture score | `A1_no_root.yaml` |
| A2 | MF-YOLO without the group level | `A2_no_group.yaml` |
| A3 | MF-YOLO without the shared displacement factor | `A3_no_disp.yaml` |
| A4 | MF-YOLO without logit adjustment (rare-class correction off) | `A4_no_logit_adj.yaml` |
| A5 | MF-YOLO without auxiliary factor losses | `A5_no_aux.yaml` |
| S1 | MF-YOLO with Linear as its own group (sensitivity run) | `S1_linear_own_group.yaml` |
| S2 | MF-YOLO with Linear inside the simple group (sensitivity run) | `S2_linear_in_simple.yaml` |
| L1 | Long-tail baseline: class-weighted loss | `L1_class_weighted.yaml` |
| L2 | Long-tail baseline: focal loss | `L2_focal.yaml` |
| L3 | Long-tail baseline: plain head with logit adjustment | `L3_flat_logit_adj.yaml` |
| B2-scratch / M1-scratch | YOLO11n plain-head baseline / MF-YOLO trained from scratch (no pretrained weights, 300 epochs, LiteFracNet protocol) | `B2_yolo11n_scratch.yaml`, `M1_mf_yolo11n_scratch.yaml` |
| Gate C-G0 | New-method track: scratch baseline reproduces ≈0.90 mAP50 with small seed spread | — |
| ARCH_…_scratch | Architecture-family screening runs from scratch (YOLOv8n, YOLOv10n, YOLO12n, YOLO26n) | `configs/ARCH_*.yaml` |
| FracEdge-YOLO | Fracture Edge-precise YOLO (approved 2026-12-03): YOLO11n + M1 Wavelet Detail-Preserving Downsampling + M2 High-Resolution Detail Injection + M3 Border Refinement Head + M4 High-Precision Box Objective | `notes/15_FRACEDGE_YOLO_DESIGN.md` |
| EDGE_full / EDGE_M34 / EDGE_M12 / EDGE_M4 | FracEdge-YOLO runs: all four modules / M3 Border Refinement Head + M4 High-Precision Box Objective / M1 Wavelet Detail-Preserving Downsampling + M2 High-Resolution Detail Injection / M4 only | `configs/EDGE_*_yolo11n_scratch.yaml` |
| EDGE2_* | FracEdge-YOLO version 2: M3 losses weighted and normalised like YOLO's own (total localisation weight unchanged); M4 alpha rises from 1 to 3 over training | `configs/EDGE2_*_yolo11n_scratch.yaml` |
| EDGE2_M3 | Version 2, M3 Border Refinement Head only (ordinary CIoU) | `configs/EDGE2_M3_yolo11n_scratch.yaml` |
| Reference (per seed) | Mean of the standard YOLO11n run and the control run (EDGE_none) at that seed; fixed 2026-12-04 before seed-1 results | `experiments/S12_FRACEDGE_V2_AND_CONTROL_REPORT.md` |
| EDGE_none | Null control: FracEdge-YOLO code path with every module switched off (must equal YOLO11n) | `configs/EDGE_none_yolo11n_scratch.yaml` |
| EDGE_M1 / EDGE_M2 / EDGE_M3 | Single-module ablations (stage E4) | `configs/EDGE_M{1,2,3}_yolo11n_scratch.yaml` |
| AP75 / AP85 | Average precision when a box must overlap its annotation by at least 75% / 85% (IoU) | — |
| FracEvi-YOLO | Fracture Evidence-aware YOLO: YOLO11n + Module A (orientation-selective strip kernels, ASK) + Module B (evidence-guided gated fusion, EGF) + Module C (distribution-guided box-quality head) + Module D (fracture-evidence head) | `FE_full_yolo11n_scratch.yaml` |
| FE_A / FE_D / FE_C | FracEvi-YOLO ablations with one module only: A strip kernels, D evidence head, C box-quality head | `FE_A_…`, `FE_D_…`, `FE_C_…` |
| FE_BD | Evidence head (D) + evidence-guided gated fusion (B); B cannot run without D because D supplies the evidence map | `FE_BD_yolo11n_scratch.yaml` |
| FE_AD / FE_ABD | Incremental ablations: A+D, then A+B+D (full model adds C) | `FE_AD_…`, `FE_ABD_…` |
| FEH-YOLO | YOLO11n + training-only Fracture-Evidence Heatmap supervision (new-method candidate rank 1) | `FEH_yolo11n_scratch.yaml` |
| MF-YOLO v2 | Recall-preserving factorized head: standard class branch for assignment/boxes, factorized scores mixed in for ranking (new-method candidate rank 2) | `MF2_yolo11n_scratch.yaml` |
| C1 / C2 | New-method track step 1 (MF-YOLO from scratch) / step 2 (new architecture module) | — |
| …_frac25 / …_frac50 | Same model trained on a fixed 25% / 50% of the training images (low-data test) | e.g. `M1_mf_yolo11n_frac25.yaml` |
| _s0, _s1, _s2 | Random seed 0, 1, 2 of a run | — |

## 2. MF-YOLO plan stages and gates

| Code | Full name |
|---|---|
| S0 | Stage 0: Kaggle preflight (environment, data counts, unit tests) |
| S1 | Stage 1: first baseline run (B2 YOLO11n plain-head baseline) |
| S2 | Stage 2: first MF-YOLO signal (MF-YOLO, random-grouping control, auxiliary-group control) |
| S3 | Stage 3: extra seeds |
| S4 | Stage 4: long-tail baselines |
| S5 | Stage 5: ablations and Linear sensitivity runs |
| S6 | Stage 6: other detectors (YOLOv8n, YOLO11s) |
| S7 | Stage 7: FracAtlas generalization test |
| S8 | Stage 8: single final test-set evaluation |
| Gate G2 | Novelty gate (no published method already does the same) |
| Gate G3 | Protocol approval gate |
| Gate G4 | Code gate (unit tests and smoke run pass) |
| Gate G5 | Go/no-go gate after the first MF-YOLO runs |
| Gate G6 | Results freeze before the test set |
| Gate G7 | Final criteria / paper framing gate |

## 3. ECR-Frac (evidence-conditioned region/context consistency) codes

| Code | Full name |
|---|---|
| ECR-Frac | Evidence-Conditioned Consistency learning for robust fracture detection: a teacher–student training method that perturbs the fracture region or its surrounding context separately and weights localisation and subtype consistency differently |
| D00 | Diagnostic 0: clean validation baseline (accuracy, localisation, subtype errors) with the trained YOLO11n baseline |
| D01 | Diagnostic 1: whole-image corruption severity curves (blur, noise, low contrast, low resolution) |
| D02 | Diagnostic 2: fracture-region vs surrounding-context vs area-matched random-mask corruption |
| Gate G1 (ECR) | Go/no-go check on region vs context: do corruptions of the fracture region and of the surrounding context cause different error patterns (localisation vs subtype), beyond an area-matched random-mask control, consistently across seeds? |
| ECR-B01 | YOLO11n plain-head baseline trained with standard corruption augmentation (blur, noise, low contrast, low resolution) |
| ECR-B03 | Uniform clean-vs-corrupted consistency control (no region/context conditioning) |
| ECR-B04 | Training-only degradation-parameter predictor baseline (PDAD-style, Gu & Chen 2026) |
| ECR-M | ECR-Frac full method (region/context corruption, localisation-focused reliability-weighted consistency) |
| Seen / held-out corruptions | Corruption types used in training (blur, noise, contrast, low resolution) / never used in training (JPEG, motion blur, darkening) |
| ECR gates G0–G5 | ECR-Frac plan gates: G0 setup, G1 region-vs-context diagnostic, G2 novelty, G3 code tests, G4 seed-repeated improvement, G5 final test |

## 4. Literature codes used in the ECR-Frac concept file

These codes come from `HMFMID\HBFMID_ECR_Frac_Research_Concept.md`. In project documents we write the paper name instead.

| Code | Paper |
|---|---|
| L01 | Chen, Wang & Lu (2026), *LiteFracNet*, Applied Sciences |
| L02 | Yu, Wang & He (2026), *FDEA-Net*, Mathematics |
| L03 | (2026) *Robustness Evaluation of YOLO-Based Fracture Detection in Low-Quality Radiographs*, Scientific Reports |
| L04 | (2026) *Progressive Degradation-Aware Distillation for Robust Indoor Object Detection*, Scientific Reports |
| L05 | (2026) *Effects of Image Degradation on Deep Neural Network Classification of Scaphoid Fracture Radiographs*, JMIR Medical Informatics |
| L06 | Zheng et al. (2022), *Localization Distillation for Dense Object Detection*, CVPR |
| L07 | Yang et al. (2022), *Focal and Global Knowledge Distillation for Detectors*, CVPR |
| L08 | (2025) *Uncertainty-Aware Gradient Stabilization for Small Object Detection*, ICCV |
| L09 | Li et al. (2026), *Consistency Beyond Contrast: contextual consistency learning for open-vocabulary detection robustness*, CVPR |
| L12 | (2025) *Hierarchical Bone Fracture Detection and Classification Using YOLOv9 with Grad-CAM++*, IEEE ICDSBS |
| L14 | Parvin & Rahman (2024), base article, Applied Intelligence |
| L15 | (2026) systematic review of YOLO-based fracture detection, PubMed |

Note: the long-tail baseline runs L1, L2, L3 (section 1) are unrelated to these literature codes.

## 5. Other terms

| Term | Meaning |
|---|---|
| mAP50 | mean average precision at box overlap (IoU) 0.5 |
| mAP50-95 | mean average precision averaged over IoU 0.50–0.95 (stricter box quality) |
| Group AP | AP after merging classes into simple / multifragmentary / incomplete fracture groups |
| Last-20-epoch mean | average validation mAP50-95 over the last 20 training epochs (steadier than the single best epoch) |
| Logit adjustment | training-only correction that boosts rare classes (Menon et al., ICLR 2021) |
| Zero-shot (FracAtlas) | testing on FracAtlas without any training on it |
