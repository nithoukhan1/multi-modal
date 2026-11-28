# 03 — Literature on HBFMID: Methods, Results and Gaps

**Date:** 2026-11-28 · **Sources:** `literature/HBFMID_Literature.json` (15 papers, inventory as of 2026-11-27) + new web checks on 2026-11-28 (listed in Part C).
**Caution:** all numbers are *reported* by the authors, not reproduced. Detection mAP, classification accuracy and composite-dataset scores must not be ranked against each other.
**González et al. 2025 (hip fracture):** not found in the project library or locally, so it is not included yet. Add it here if you upload it.

---

## Part A — Papers that use HBFMID

### A1. Detection on the publisher split (directly comparable to us)

| ID | Paper (venue, year) | Method | Reported result on HBFMID | Novelty level | Main weakness |
|---|---|---|---|---|---|
| H01 | Parvin & Rahman, *Applied Intelligence* 2024 (base) | YOLOv8m, AdamW, 200 ep | P 95, R 93, **mAP50 92**, mAP50-95 48 (validation) | Dataset | Off-the-shelf model; validation-only per-class; single run |
| H03 | ASES Congress 2025 | YOLOv3-tiny / v5n / v9t / v10n fine-tuning | mAP50 90.2–92.3; mAP50-95 48.3–51.1 (YOLOv9t best 51.1) | Benchmark | No new method |
| H04 | *J. Comp. Networks Arch. HPC* 2025 | YOLOv5/8/10/11 comparison | mAP50 99.49 (YOLOv11, abstract) | Benchmark | Implausibly high; split unclear |
| H05 | **LiteFracNet**, *Applied Sciences* 2026 (MDPI) | YOLO11n + C3-CFormer, C2Mona, OFPN neck, FED-Head | **mAP50 93.53**, 2.41 M params, 8.1 GFLOPs; 5-run mean 93.46 ± 0.34 vs YOLO11n 90.03 ± 0.31 | Architecture | No code verified; no external test |
| H15 | IEEE RAAICON 2025 | "Improved YOLOv11" + K-fold CV | mAP50 97.2, F1 95.1 | Architecture (unclear) | K-fold on augmented images; protocol unclear |
| H14 | APSURS 2026 (abstract) | Separate X-ray / MRI YOLOv8n + late fusion + rules ("agentic") | mAP50 96.98, mAP50-95 59.77 | System | Abstract only; own 80/10/10 re-split |

### A2. Detection with other protocols

| ID | Paper | Method | Result | Note |
|---|---|---|---|---|
| H02 | IEEE ICDSBS 2025 | **Hierarchical YOLOv9** (bone type → fracture), Grad-CAM++ | 96.5 (bone type), 93.5 mAP50 (fracture) | Extra X-ray images; hierarchy is *anatomy → fracture*, not subtype structure |
| H07 | **FDEA-Net**, *Mathematics* 2026 | Detail-boosted + rotation-aware feature encoding | 97.5 mAP50 / 66.4 mAP50-95 on an HBFMID X-ray subset (trained on clinical data) | External-style test, but class mapping unclear |
| H11 | *IJEMS* 2026 | DETR | 80.9 mAP on a 3,000-image composite (304 HBFMID) | Cannot isolate HBFMID |

### A3. Classification (not comparable with detection AP)

| ID | Paper | Method | Result |
|---|---|---|---|
| H06 | *Intelligence-Based Medicine* 2026 | ROI crops from YOLO boxes; 7 CNN/ViT backbones; temperature scaling; Grad-CAM/IG | ViT-B 97% acc; calibration improves Brier |
| H08 | IEEE QPAIN 2026 | ResNet101/DenseNet121 features + SVM/RF/LR/XGB | up to 99.67% acc |
| H09 | IEEE OTCON 2026 | EfficientNet-B4 + attention + weighted CE + focal | 98% test acc (10-class) |
| H10 | *JIIM* (Springer) 2026 | EfficientNet-B4 + residual MLP + adaptive feature selection + RBF-SVM | 96.97% acc; also FracAtlas 89.49% |
| H12 | *Diagnostics* 2026 | Attention EfficientNet-B3 on MultiBoneX (MURA+FracAtlas+HBFMID+LERA) | 75.0% (22 classes) |
| H13 | *JTRIK* 2026 | Finger-fracture transfer learning (FracAtlas+HBFMID) | No numbers |

## Part B — What the literature tells us (step-by-step synthesis)

**Step 1. Where the field is.** On the publisher split, honest YOLO baselines sit at ~90–92% mAP50 and ~48–51% mAP50-95. The best peer-reviewed *architecture* paper is LiteFracNet (93.5%). Claims of 97–99% come from their own re-splits or K-fold protocols and are not comparable with the official split.

**Step 2. What kinds of contributions have been published.**
* Benchmarks of YOLO versions (H03, H04) — saturated, no longer publishable in Q2/Q3.
* Architecture modules (H05 LiteFracNet, H15, H07 FDEA-Net) — the dominant route; reviewers are increasingly wary of "module stacking".
* Classification pipelines (H06, H08–H10) — different task.
* Hierarchy: only H02, and it is *anatomy → fracture*, sequential, with extra data.

**Step 3. Gaps (none of the 15 papers addresses these):**

| Gap | Evidence |
|---|---|
| **G1. Label structure is ignored.** All detectors treat the 10 classes as independent, although they are compositions (pattern × displacement) that follow AO/OTA morphology (simple: spiral/oblique/transverse; multifragmentary: segmental/comminuted). | Our data report Step 8; Parvin Table 5 shows the worst classes are fine-grained ones. |
| **G2. Long tail is not handled in detection.** Linear (22 boxes) and Segmental (21) have no tailored method; only classification papers use weighted/focal losses. | 35:1 imbalance; no detection paper reports tail-class AP separately. |
| **G3. No external generalization test.** All detection papers evaluate only within HBFMID. | FDEA-Net is the only external-style evaluation, in the opposite direction (trained elsewhere, tested on HBFMID). |
| **G4. Mixed-modality confound unstudied.** No paper reports per-modality results or the Comminuted–MRI correlation. | Data report Step 5. |
| **G5. "Healthy" box semantics** (huge boxes) never discussed; no paper reports fracture-only macro AP. | Data report Step 4. |
| **G6. Weak statistics.** Only LiteFracNet reports multiple runs. | Part A. |
| **G7. Efficiency vs accuracy.** LiteFracNet is the only lightweight-focused paper. | Part A. |

## Part C — Nearest methods outside HBFMID (novelty boundary, checked 2026-11-28)

| Work | What it does | Overlap with our candidate ideas | Difference |
|---|---|---|---|
| hYOLO (Tsenkova et al., arXiv 2510.23278, 2025) | Hierarchical classes + modified loss in YOLOv8, non-medical | Hierarchical class structure in a YOLO head | Tree hierarchy, no attribute factorization, no partial attributes, not medical |
| H02 Hierarchical YOLOv9 (ICDSBS 2025) | Sequential bone-type → fracture detection | Hierarchy on HBFMID | Anatomy hierarchy, two-step; not morphology/displacement |
| Krause, Heinrich & Keuth (arXiv 2512.14196, BVM 2026) | Maps global AO morphology codes onto fracture boxes; patch-level multiclass classification | AO morphology at box level | Two-stage (detector + patch classifier); not factorized; different data |
| SCFAST-YOLO (Wang et al., *Front. Med.* 2025, doi 10.3389/fmed.2025.1635016) | YOLOv8 + decoupled dual head for AO type A/B/C, CT, 332 cases | AO classification inside YOLO | Flat AO classes; decoupling is cls/reg, not attribute factorization |
| Pate et al. (arXiv 2504.10889, 2025) | Rib fracture multi-label attributes with hyperbolic embeddings | Fracture attributes (displacement, morphology) | Classification, CT ribs, embedding-based |
| Equalization Loss v2 (Tan et al., CVPR 2021) / LOCE / Seesaw | Long-tail detection by gradient re-balancing | Long-tail handling | Generic, not structure-aware; good **baselines** for us |
| LiteFracNet (H05), FDEA-Net (H07), Fracture-YOLO (arXiv 2509.23408), FracDetNet (arXiv 2509.23416) | Attention / multi-scale / detail / rotation modules | Architecture improvements | Module-level; our recommended idea is orthogonal (head/label structure) |
| Domain-adversarial elbow fracture classification (arXiv 2611.13308) | Gradient-reversal domain head, X-ray→X-ray | Debiasing idea (candidate I2) | Classification, single modality |
| MURA→FracAtlas YOLO feasibility study (RSNA *Radiology* 2025, doi 10.1148/radiol.243548 / medRxiv 2024.01.17.24301244) | Cross-dataset fracture detection to FracAtlas | External evaluation | Different training data; confirms FracAtlas is accepted as an external test |

**Conclusion of the novelty check:** I found no published single-stage detector that factorizes fracture subtype into clinically defined morphology attributes (pattern family, fragmentation, displacement) with partial supervision to help rare classes, and none on HBFMID that adds an external FracAtlas test. This is a search over publisher pages, arXiv and search engines on 2026-11-28, not a systematic review; a full-text check of hYOLO and Krause et al. is planned before we lock the idea (Phase 2).
