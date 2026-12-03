# 12 — Integrated multi-module method: FracEvi-YOLO (Fracture Evidence-aware YOLO)

**Date:** 2026-12-03 · **Aim (fixed):** a novel-method SCI JCR Q2/Q3 article on HBFMID · Codes: `docs/GLOSSARY.md`

---

## 1. How published fracture-detection method papers are built (module by module)

| Paper | Dataset | Base | Modules (where) | What each targets | Evidence |
|---|---|---|---|---|---|
| **LiteFracNet** (Chen, Wang & Lu 2026, *Applied Sciences*) | **HBFMID** + GRAZPEDWRI-DX | YOLO11n, from scratch | **A C3-CFormer** (backbone: C3-style block with ConvFormer token mixing + convolutional gated linear unit) · **B C2Mona** (backbone: partial-channel multi-scale depthwise "Mona" adapter) · **C OFPN** (neck: SPDConv + OmniKernel large/frequency kernels + fusion module) · **D FED-Head** (shared-convolution detection head) | A: context; B: fine detail; C: cross-scale interaction; D: lighter head | Single-run ablations A +1.4, B +0.5, C +2.5, D +0.4, full +3.65 mAP50; main claim 5 seeds (90.03 → 93.46, p < 0.001); mAP50 only; no code |
| **FDEA-Net** (Yu, Wang & He 2026, *Mathematics*) | clinical data; tested on HBFMID X-ray subset | YOLO | **FDE** fracture detail enhancer (high-frequency cues) · **RAE** rotation-aware encoder (orientations) | thin fracture lines; varied orientation | 97.5 mAP50 on HBFMID X-ray subset (no fine-tuning) |
| **BF-YOLOv11n** (Zhang & Ji 2025, *Sensors*) | FracAtlas + GRAZPEDWRI-DX + Kaggle (merged) | YOLO11n | **Bone-MSCA** (backbone end: 1×21 / 21×1 / oblique dilated convs summed + deformable conv + Sobel edge gate + SE) · **Focal-SIoU** loss | fracture lines at several orientations; box regression | Single runs, +1.24 mAP50 |
| **Fracture-YOLO** (Sun, Yu & Zou 2025, arXiv) | GRAZPEDWRI-DX | YOLOv8 | **CRSelector** attention (neck; critical regions via global texture) · **ScA head** (scale-aware weighting) | critical regions; scale | +4 mAP50, +3 mAP50-95 |
| **FracDetNet** (Sun & Zou 2025, arXiv) | GRAZPEDWRI-DX | YOLOv8 | **DFA** dual-focus (global + local) attention · **MC** multi-scale calibration head | local vs global; scale | +4.2 mAP50 |
| **SCFAST-YOLO** (Wang et al. 2025, *Front. Med.*) | CT distal radius | YOLOv8 | SCConv backbone · C2f-Faster-EMA · FDPN neck · TADDH dual head | efficiency; multi-scale; task decoupling | +2.1 mAP50 |

**Pattern:** a successful method paper combines **3–4 modules**, each placed in a different part of the detector (backbone / neck / head / training), each justified by a fracture-specific weakness, plus a full incremental ablation table. Novelty is judged on the **design and integration**, not on every block being invented from nothing (LiteFracNet's blocks adapt ConvFormer, Mona and OmniKernel).

## 2. Our measured weaknesses on HBFMID (all from our own 3-seed experiments)

| # | Weakness | Evidence |
|---|---|---|
| W1 | **Box precision is the bottleneck** (classification is not) | mAP50 ≈ 0.91 but mAP50-95 ≈ 0.50; subtype correct 95–99% once found |
| W2 | **Missed fractures** | recall 0.82–0.87 |
| W3 | **Both local evidence and context matter** | corrupting only the fracture region (4.6% of image) removes up to half of detections; corrupting only the context also costs 3–47 recall points; random patch: no effect |
| W4 | **Fractures are thin, elongated, oriented lines** | box aspect 0.87–1.52 by class; domain knowledge (cortical breaks) |
| W5 | **Little supervision when training from scratch** | 1,347 images, ≈1.15 boxes per image |
| W6 | **Fragile to image degradation** | mild noise: recall 0.85 → 0.31; fixed by corruption augmentation (96% of clean kept) |

## 3. Proposed method: FracEvi-YOLO — four integrated modules + a robust training recipe

```mermaid
flowchart LR
  I[Radiograph / MRI 640x640] --> BB[YOLO11n backbone<br/>with ASK blocks - Module A]
  BB --> P3[P3] & P4[P4] & P5[P5]
  P3 & P4 --> EV[Evidence head - Module D<br/>predicts fracture-evidence map]
  EV -->|gate| N[Evidence-guided gated fusion neck - Module B]
  P3 & P4 & P5 --> N
  N --> H[Quality-aware head - Module C<br/>DFL box + class x localisation quality]
  H --> O[Boxes + 10 fracture classes]
  BOXES[GT boxes] -.training only.-> HM[Gaussian evidence maps] -.loss.-> EV
```

| Module | Where | What it does | Weakness | Inspiration (verified) | How it differs (novelty) |
|---|---|---|---|---|---|
| **A — ASK block** (Anisotropic Selective-Kernel) | Backbone C3k2 bottlenecks at P4/P5 | Parallel depthwise **large strip** convolutions in 4 orientations (horizontal, vertical, two diagonals) + a per-pixel **selection gate** that chooses the orientation mix (LSK-style spatial selection) | W4, W1 | Strip R-CNN (AAAI-26: orthogonal large strip convs for slender objects); LSKNet (ICCV 2023: spatial kernel selection); Bone-MSCA (Sensors 2025: fixed sum of directional convs for fractures) | Adaptive per-pixel **orientation selection** among 4 strip directions (Bone-MSCA sums fixed branches; Strip R-CNN uses sequential orthogonal strips only; LSKNet selects square kernels by size) |
| **B — Evidence-guided gated fusion neck** | Neck top-down / bottom-up merges (P3–P5) | Replaces plain concatenation: a spatial gate decides, per pixel, how much **local detail** vs **up-sampled context** to keep; the gate is conditioned on the predicted evidence map from Module D | W3, W2 | Our region-vs-context diagnostic; LiteFracNet OFPN; BiFPN weighted fusion (EfficientDet 2020); scale-sensitive fusion (ASC-YOLO 2025) | Gate **driven by a supervised fracture-evidence map** — fusion is told *where* fracture evidence is. No fracture paper found with evidence-supervised fusion gating |
| **C — Quality-aware head** | Detection head | A tiny branch reads statistics of the DFL box distribution (top-k probabilities per side) and predicts **localisation quality**; final score = class score × quality, so precise boxes rank higher | W1 | GFLv2 Distribution-Guided Quality Predictor (CVPR 2021); VarifocalNet (CVPR 2021) | Not found in any YOLO fracture-detection paper; adapted to YOLO11's DFL and task-aligned assignment |
| **D — Evidence head (FEH)** | On P3, P4 | Predicts a soft fracture-evidence map; **trained from box labels** (elliptical Gaussians, focal loss); its output feeds Module B's gate | W5, W2, W3 | CenterNet heatmaps (2019); TDDC-YOLO crack centre-line branch (2026); YOLO26 training-only segmentation branch (2026) | Box-derived fracture-evidence supervision **used inside the architecture** (gating), not only as an auxiliary loss — this is the integrating idea of FracEvi-YOLO |
| **E — Robust training recipe** | Training | Standard corruption augmentation (blur, noise, contrast, resolution) | W6 | Our robustness study | Gives the method a robustness section (held-out corruptions, FracAtlas) that LiteFracNet lacks |

**Integration logic:** Module D learns *where* fracture evidence is → Module B uses it to fuse local detail and context correctly → Module A gives the backbone orientation-adaptive line features to fuse → Module C makes sure the most precisely localised boxes win at ranking. Each module targets a measured weakness, and they are connected rather than stacked.

**Where FEH-YOLO and MF-YOLO v2 fit:**
* **FEH-YOLO becomes Module D** (and the core integrating idea).
* **MF-YOLO v2 is left out** of the main design: MF-YOLO raised recall but lowered box precision, which conflicts with the main weakness (W1). It can be revisited as an optional head variant only if Module C is not enough.

## 4. Novelty check (2026-12-03)

* No fracture-detection paper found with: orientation-*selective* large strip kernels (A); evidence-map-supervised fusion gating (B + D); distribution-guided localisation quality in YOLO (C).
* Closest works and our differences are listed in the table above; full-text checks of Strip R-CNN, LSKNet, GFLv2 and Fracture-YOLO's CRSelector are part of the next step before coding.
* Novelty claim for the paper: *an evidence-aware detector for fracture detection in which a box-supervised fracture-evidence map guides multi-scale fusion, combined with orientation-selective strip kernels and distribution-guided localisation quality; validated on HBFMID (and FracAtlas) with 5-seed paired statistics, ablations and a robustness benchmark.*

## 5. Experiments and ablation plan (all from scratch, 300 epochs, LiteFracNet protocol)

| Stage | Configs | Seeds | Purpose |
|---|---|---|---|
| S1 module screening | baseline (have), +A, +D, +B+D, +C | 2 each (≈ 8 runs) | Which modules help; drop any that hurts |
| S2 incremental | +A → +A+B+D → +A+B+C+D (full) | 2 each | The ablation table (as in LiteFracNet Table 7, but 2 seeds) |
| S3 main claim | baseline vs full | 5 each (paired) | Paired t-test, p < 0.05 |
| S4 capacity control | YOLO11n widened to the same parameter count | 3 | Gain is not just more parameters |
| S5 robustness | full + corruption augmentation | 3 | Robustness section (held-out corruptions) |
| S6 second dataset | baseline vs full on FracAtlas (official split; already on your Kaggle) | 3 each | Generalisation to another fracture dataset |
| S7 test set | all frozen models, once | — | Final reported numbers |

**Compute:** ≈ 35–45 GPU-hours (≈ 1.5 Kaggle weeks). **Implementation:** ≈ 3–4 days with unit tests.

**Go/no-go:** after S1–S2, continue to S3 only if the full model beats the baseline by ≥ +1.0 mAP50 on the 2-seed mean with mAP50-95 not lower. Final paper criterion: paired t-test p < 0.05 over 5 seeds.

**Odds (honest):** a multi-module design gives more chances than a single change: ≈ 40–50% for a significant +1–2 mAP50 over 5 seeds; higher (≈ 55–65%) for a clear mAP50-95 gain, because Module C targets box precision directly.

## 6. Access needed
* **Nothing mandatory** — HBFMID and FracAtlas are already on your Kaggle.
* **Optional, for a stronger Q2 submission:** a Kaggle copy of **GRAZPEDWRI-DX** (20,327 paediatric wrist radiographs; LiteFracNet's second dataset). Training on it takes ~6–8× longer per run, so we would only run baseline vs full (3 seeds each).
