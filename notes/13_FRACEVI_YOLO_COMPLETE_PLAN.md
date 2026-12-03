# 13 — FracEvi-YOLO (Fracture Evidence-aware YOLO): complete plan

**Date:** 2026-12-03 · **Status:** PROPOSED — building starts after your "go" · Codes: `docs/GLOSSARY.md` · Short design: `notes/12_FRACEVI_YOLO_DESIGN.md`
**Aim:** a novel-method SCI JCR Q2/Q3 article on the Human Bone Fractures Multi-modal Image Dataset (HBFMID).

---

## Part 1 — The idea in plain words

A fracture detector must answer two questions: *where is the fracture evidence?* and *how exactly does the box fit around it?* Our experiments on HBFMID showed that the standard YOLO11n model:
* classifies the fracture type almost perfectly once it finds the fracture (95–99%), but
* places boxes imprecisely (mAP50-95 ≈ 0.50 while mAP50 ≈ 0.91) and misses ≈ 15% of fractures,
* depends on a small local region (corrupting 4.6% of the image around the fracture removes up to half of the detections) **and** on the surrounding anatomy,
* learns from very little supervision when trained from scratch (≈ 1.15 boxes per image).

**FracEvi-YOLO teaches the network an explicit "fracture-evidence map" and uses that map inside the architecture**: the backbone extracts orientation-adaptive line features, an evidence head predicts where fracture evidence lies (supervised from the box labels), the neck uses this map to decide pixel-by-pixel how much local detail versus anatomical context to fuse, and the head ranks boxes by how precisely they are localised. Every module targets a weakness we measured on HBFMID, and the modules are connected through the evidence map rather than simply stacked.

## Part 2 — Framework

### 2.1 Architecture (built on YOLO11n, trained from scratch like LiteFracNet)

```mermaid
flowchart TB
  IN[Input 640x640] --> S[Stem + stages 0-3<br/>unchanged]
  S --> L4[Layer 4 C3k2 -> P3 80x80]
  L4 --> L5[Conv] --> L6[Layer 6: C3k2-ASK -> P4 40x40<br/>Module A]
  L6 --> L7[Conv] --> L8[Layer 8: C3k2-ASK<br/>Module A] --> L9[SPPF] --> L10[C2PSA -> P5 20x20]
  L4 --> EH3[Evidence head on P3<br/>Module D]
  L6 --> EH4[Evidence head on P4<br/>Module D]
  EH3 --> E3((E3 80x80))
  EH4 --> E4((E4 40x40))
  L10 --> U1[Upsample] --> G12[EGF 12: P5-up + P4<br/>Module B, gate uses E4]
  L6 --> G12
  G12 --> C13[C3k2] --> U2[Upsample] --> G15[EGF 15: + P3<br/>gate uses E3]
  L4 --> G15
  G15 --> C16[C3k2 -> N3]
  C16 --> D17[Conv] --> G18[EGF 18: + C13<br/>gate uses E4] --> C19[C3k2 -> N4]
  C19 --> D20[Conv] --> G21[EGF 21: + P5<br/>gate uses pooled E4] --> C22[C3k2 -> N5]
  C16 & C19 & C22 --> HD[Detect head + quality branch<br/>Module C]
  HD --> OUT[Boxes, 10 classes, score = class x quality]
  E3 & E4 -.training loss vs Gaussian maps from GT boxes.-> LOSS[(Focal heat loss)]
```

Layer numbers follow Ultralytics `yolo11.yaml`. Unchanged: stem, stages 0–5, SPPF, C2PSA, C3k2 blocks of the neck, box regression (DFL), task-aligned assignment.

### 2.2 The modules

**Module A — ASK block (Anisotropic Selective-Kernel), replaces the bottlenecks of C3k2 at layers 6 and 8**
* Input X (C channels). A 3×3 depthwise conv gives local features U₀.
* Four depthwise **large strip** branches on U₀, kernel length k = 11: horizontal (1×k), vertical (k×1), diagonal 45° and 135° (k×k depthwise kernels masked to their diagonal). Outputs U₁…U₄.
* **Orientation selection:** for each branch take channel-mean and channel-max maps → concatenate (8 maps) → 7×7 conv → 4 maps → softmax across the 4 orientations at every pixel → weights w₁…w₄.
* Y = Conv1×1( Σ wᵢ ⊙ Uᵢ ) ; output = X + X ⊙ Y (attention-style residual).
* Cost: depthwise only, ≈ +0.03–0.05 M parameters per block.

**Module D — Evidence head (EH), on backbone P3 (layer 4) and P4 (layer 6)**
* 3×3 conv → SiLU → 1×1 conv → logit map (1 channel). E = sigmoid(logit).
* Training target: for every fracture box (Healthy excluded) an elliptical Gaussian with σx = 0.25·w, σy = 0.25·h, peak 1 at the box centre; maps combined by maximum.
* Loss: penalty-reduced pixel focal loss (CenterNet), averaged over the two levels, weight λ_E = 0.5.

**Module B — EGF (Evidence-guided Gated Fusion), replaces the four Concat layers of the neck (12, 15, 18, 21)**
* Inputs: a (up-sampled / down-sampled context path), b (lateral path), evidence E resized to the same grid.
* Gate input: [mean_c(a), mean_c(b), E] → 3×3 conv → 2 maps → sigmoid → gₐ, g_b.
* Output: Concat[ a ⊙ (0.5 + gₐ), b ⊙ (0.5 + g_b) ] — same channel count as the original Concat, so the following C3k2 blocks are unchanged. The gate can emphasise local detail where E is high and context elsewhere.

**Module C — Quality-aware head (distribution-guided localisation quality)**
* For every anchor, the DFL head already predicts 4 distributions (16 bins). Take softmax, the top-4 probabilities and the mean of each side → 20 numbers → MLP (20 → 32 → 1) → sigmoid → quality q.
* Class probability p_c is replaced by p_c · q everywhere (assignment, loss, ranking) using the pseudo-logit trick we already use; sharp, confident box distributions (precise boxes) therefore rank higher.

**Recipe E — corruption augmentation** (blur, noise, low contrast, low resolution, p = 0.5), used in the robustness experiments.

### 2.3 Loss
L = L_box (CIoU) + L_DFL + L_cls (BCE on p_c·q with task-aligned soft targets) + λ_E · L_evidence. All weights except λ_E = 0.5 are Ultralytics defaults; nothing is tuned on the test set.

## Part 3 — Why it is novel (closest works and differences)

| Closest work | What it does | FracEvi-YOLO difference |
|---|---|---|
| **LiteFracNet** (Chen et al. 2026, Applied Sciences; HBFMID) | ConvFormer context block, Mona detail adapter, OmniKernel cross-scale neck, shared head | We supervise an explicit **fracture-evidence map** and use it to **gate fusion**; orientation-selective line kernels; localisation-quality ranking. None of these appear in LiteFracNet |
| **Bone-MSCA / BF-YOLOv11n** (Zhang & Ji 2025, Sensors) | Fixed **sum** of horizontal/vertical/oblique convs + deformable conv + Sobel edge gate + SE | Module A **selects** the orientation per pixel (softmax over 4 directions); no fixed edge operator; used together with evidence-guided fusion |
| **Strip R-CNN** (AAAI-26, remote sensing) | Sequential orthogonal large strip convs for slender objects | Adds diagonal strips and per-pixel orientation selection; fracture domain |
| **LSKNet** (ICCV 2023) | Spatial selection among square kernels of different sizes | Selection among **orientations** of strip kernels |
| **FDEA-Net** (Yu et al. 2026, Mathematics) | Detail enhancer + rotation-aware encoder | No supervised evidence map, no evidence-guided fusion, no quality ranking |
| **Fracture-YOLO / FracDetNet** (2025, arXiv) | Critical-region / dual-focus attention learned implicitly | Our attention signal (evidence map) is **explicitly supervised** from box labels and validated by a region-vs-context analysis |
| **CenterNet** (2019), **TDDC-YOLO** (2026, wood cracks), **YOLO26** (2026) | Heatmap supervision / training-only auxiliary branches | We use the supervised map **inside the architecture** to guide multi-scale fusion |
| **GFLv2** (CVPR 2021) | Distribution-guided quality predictor in GFL detectors | Adapted to YOLO11's DFL + task-aligned assignment; first use for fracture detection found |

**Paper novelty statement:** an evidence-aware fracture detector in which a box-supervised fracture-evidence map guides multi-scale feature fusion, combined with orientation-selective strip kernels and distribution-guided localisation quality, each motivated by measured failure modes on HBFMID and validated with multi-seed paired statistics, ablations, robustness and a second dataset.

## Part 4 — Implementation (≈ 3–4 days, before any Kaggle run)

| Step | File | Content | Unit tests |
|---|---|---|---|
| 1 | `src/fracevi/ask.py` | ASK block and C3k2-ASK wrapper | output shape = input; orientation weights sum to 1; gradients reach all 4 branches; parameter count |
| 2 | `src/fracevi/evidence.py` | Evidence head + Gaussian targets + focal heat loss (reuses `mf_yolo/feh.py`) | peaks at box centres, Healthy excluded, loss decreases for correct maps |
| 3 | `src/fracevi/egf.py` | EGF gated fusion, drop-in for Concat | same channels as Concat; gate in (0,1); identity-like at init |
| 4 | `src/fracevi/quality.py` | DFL-statistics quality branch, pseudo-logit score composition | quality in (0,1); sharp distributions → higher quality; finite in FP16 |
| 5 | `src/fracevi/model.py` | Surgery on a YOLO11n model: replace layers 6/8, 12/15/18/21, attach EH, wrap head; custom forward computing E before the neck | full forward/backward; save/reload `best.pt`; inference identical in train/eval paths; `torch.cuda` AMP |
| 6 | `configs/FE_*.yaml` | One config per ablation variant (switches for A, B, C, D, E) | smoke run of every config on the local GPU |
| 7 | evaluation | existing `evaluate.py`, `robustness.py` + new `visualize.py` (Part 6) | runs on saved weights |

Every config uses the same notebook (`kaggle_train.ipynb`); only `CONFIG`/`SEED` change.

## Part 5 — Experiments, evaluation and comparison

### 5.1 Protocol (same as LiteFracNet)
Official split 1,347 / 128 / 64; from scratch; 300 epochs; SGD lr0 0.01; batch 16; 640 px; Ultralytics 8.4.220; T4. Model selection on validation; **test set evaluated once at the end**.

### 5.2 Run plan

| Stage | Runs | Seeds | Purpose |
|---|---|---|---|
| S1 single modules | +A, +D, +B+D (B needs D), +C | 2 | Which modules help (drop harmful ones) |
| S2 incremental ablation | +A → +A+D → +A+B+D → +A+B+C+D (full) | 2 | Ablation table |
| **Gate** | full vs baseline | — | continue if ≥ +1.0 mAP50 (2-seed mean) and mAP50-95 not lower |
| S3 main claim | full and baseline | 5 each | paired t-test p < 0.05 |
| S4 capacity control | YOLO11n widened to the same parameters/GFLOPs | 3 | gain ≠ just more parameters |
| S5 robustness | full + recipe E vs baseline + E | 3 | seen / held-out corruptions |
| S6 second dataset | FracAtlas official split, baseline vs full | 3 | generalisation |
| S7 test set | all frozen models, once | — | final numbers |
≈ 40–45 GPU-hours (≈ 1.5–2 Kaggle weeks).

### 5.3 Metrics
mAP50 (headline, comparable with LiteFracNet), mAP50-95, AP75, precision, recall, F1, per-class AP with box counts, fracture-class average, group AP (simple / multifragmentary / incomplete), parameters, GFLOPs, FPS on T4, seen/held-out corruption mAP, FracAtlas AP50 and false positives per normal image. Statistics: mean ± SD over seeds, paired differences with 95% CI, paired t-test; bootstrap CI on the test set.

### 5.4 Comparisons
1. **Re-trained under our identical protocol (fair):** YOLOv8n, YOLOv10n, YOLO11n, YOLO12n, YOLO26n (scratch, already partly run), YOLO11s (capacity), and a **re-implementation of Bone-MSCA** (its equations are published) as the closest module competitor.
2. **Reported numbers (labelled as reported, different protocols):** LiteFracNet 93.53 / 93.46 ± 0.34 mAP50 (same protocol as ours, scratch); Parvin & Rahman YOLOv8m 92.0; ASES 2025 YOLOv9t 91.3 / 51.1; others from the HBFMID inventory. Note: if FracEvi-YOLO does not exceed LiteFracNet's reported 93.5, the paper frames LiteFracNet as reported-protocol reference and centres the claim on controlled, multi-seed gains over re-trained baselines plus mAP50-95 (which LiteFracNet does not report).

## Part 6 — Visualizations for the paper

| Figure | Shows |
|---|---|
| F1 | Overall FracEvi-YOLO architecture |
| F2 | The four modules in detail (ASK, evidence head, EGF, quality branch) |
| F3 | Dataset overview: class distribution, box sizes, examples (X-ray and MRI) |
| F4 | **Predicted evidence maps** next to ground-truth boxes |
| F5 | **EGF gate maps**: where the neck relies on local detail vs context |
| F6 | **ASK orientation maps**: which direction is selected along fracture lines |
| F7 | EigenCAM / Grad-CAM: baseline vs FracEvi-YOLO |
| F8 | Qualitative detections (true positives, misses, false alarms) baseline vs ours |
| F9 | Precision–recall curves and per-class AP bars |
| F10 | Confusion matrices baseline vs ours |
| F11 | Ablation chart (incremental modules, mean ± SD) |
| F12 | Accuracy vs parameters / GFLOPs / FPS (efficiency plot) |
| F13 | Robustness curves vs corruption severity |
| F14 | FracAtlas example detections |

## Part 7 — Timeline

| Week | Work | Who |
|---|---|---|
| 1 | Full-text novelty checks (Strip R-CNN, LSKNet, GFLv2, CRSelector); implement modules A–D with unit tests; smoke runs | me |
| 2 | S1–S2 screening and incremental ablation (≈ 20 runs) | you run on Kaggle, I analyse |
| 3 | Gate decision; S3 (5 seeds), S4 control, S5 robustness, S6 FracAtlas | you run, I analyse |
| 4 | S7 test set; all figures and tables | me (you: one evaluation notebook) |
| 5–7 | Manuscript drafting and revision | me drafting, you reviewing |
| 8 | Journal selection (verify JCR quartile) and submission | you submit |

## Part 8 — Chances of success (honest)

| Outcome | Estimate | Why |
|---|---|---|
| Full model improves **mAP50-95** significantly (5 seeds, p < 0.05) | ≈ 55–65% | Module C targets box precision directly; box precision has the most headroom (0.50) |
| Full model improves **mAP50** by ≥ +1 significantly | ≈ 40–50% | mAP50 is near 0.91 and noisy (± 0.9); five YOLO generations differed by ≤ 1.3 |
| Beats LiteFracNet's **reported** 93.5 mAP50 | ≈ 20–30% | Their number is unverified (no code); not required if we frame comparisons fairly |
| Publishable method paper (Q2/Q3) overall | ≈ 50–60% | Multi-module design gives several chances; ablations, evidence maps, robustness and a second dataset add value even if some modules are neutral |

**Risks and fallbacks:** if a module hurts, it is dropped at S1 (the ablation table will show it); if the full model's gain is mainly in mAP50-95, the paper is framed around precise fracture localisation; if neither gate passes, we revisit with the reserve (LiteFracNet-neck reconstruction) using the same infrastructure.
