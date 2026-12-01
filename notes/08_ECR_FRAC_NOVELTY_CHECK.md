# ECR-Frac (Evidence-Conditioned region/context consistency) — novelty check

**Date:** 2026-11-30 · **Status:** UPDATED 2026-12-01 — both 2026 papers read in full; **Gate ECR-G2 (novelty lock) PASS (scoped)**, see `experiments/S5_ECR_B01_AND_NOVELTY_REPORT.md` Part B · **Concept:** `notes/07_ECR_FRAC_CONCEPT.md`

## 1. What ECR-Frac claims (mechanism elements)

| Element | Description |
|---|---|
| E1 | Teacher–student consistency (distillation) between clean and corrupted views, training only; deployed model = plain YOLO11n |
| E2 | Corruption applied **separately** to the fracture region (box + margin) and to the surrounding context, with area-matched random-patch controls |
| E3 | **Separate reliability weights** for localisation consistency and subtype (class) consistency, computed per instance from teacher stability under the region/context perturbation |
| E4 | Applied to fracture detection, evaluated on corruption robustness (blur, noise, contrast, resolution) |

## 2. Closest works found (2026-11-30)

| Work | Verified how | E1 | E2 | E3 | E4 | Difference from ECR-Frac |
|---|---|---|---|---|---|---|
| **Xue, Zhang, Zhao, Wang, Maimaiti, Zhang & Li (2026)**, *Robustness evaluation of YOLO-based fracture detection in low-quality radiographs*, Scientific Reports (doi 10.1038/s41598-026-68627-y; concept code L03) | Crossref record (title, authors, date 22 Sep 2026; uses FracAtlas + a hospital cohort). Full text paywalled | ? | ? | ? | ✓ (evaluation) | Appears to be a robustness **evaluation** of YOLO on degraded fracture X-rays. Must read full text to see whether it also proposes a training method |
| **Gu & Chen (2026)**, *Progressive degradation-aware distillation for robust indoor object detection*, Scientific Reports 16:35431 (doi 10.1038/s41598-026-63984-0; concept code L04) | Crossref record (title, authors, date 1 Aug 2026). Full text paywalled | ✓ (degradation-aware distillation) | ? | ? | ✗ (indoor objects) | Closest training mechanism (distillation under degradation). Must read full text: if it already separates object vs background or localisation vs classification, ECR-Frac's novelty shrinks to the medical application |
| **Li et al. (2026)**, *Consistency Beyond Contrast: Contextual Consistency Learning*, arXiv 2603.26179 (CVPR 2026 poster; concept code L09) | Full text read | ✗ (no teacher; contrastive loss to class centroids) | ~ (keeps objects fixed, replaces backgrounds via generated images) | ✗ (fixed scalar weights) | ~ (corruption only as an extra evaluation) | Context changes for open-vocabulary detection; no region-vs-context split of the loss, no task-specific weights |
| **Zhou et al. (2021/22)**, *SSMD: Semi-supervised medical image detection with adaptive consistency and heterogeneous perturbation*, Medical Image Analysis (arXiv 2106.01544) | Full text read | ✓ (mean teacher) | ~ (adversarial noise concentrated on foreground) | ✗ (one shared adaptive weight multiplies both class and box consistency) | ✗ (semi-supervised, not corruption) | **Important precedent:** adaptive per-instance consistency weights in medical detection exist, but shared between localisation and classification |
| Zheng et al. (2022), *Localization Distillation for Dense Object Detection*, CVPR (concept code L06) | Known | ✓ | ✗ | ~ (localisation distilled separately from class, but not reliability-conditioned) | ✗ | Separate localisation distillation exists; ECR must differ by region/context-conditioned reliability |
| Yang et al. (2022), *Focal and Global Knowledge Distillation*, CVPR (concept code L07) | Known | ✓ | ✓ foreground/background feature distillation | ✗ | ✗ | Foreground/background separation in distillation exists (features, not corrupted views) |
| Foreground-guided occlusion with consistency (source-free detection, 2026, Springer) | Abstract | ✓ | ✓ (occlusion only on foreground) | ✗ | ✗ (occlusion) | Region-targeted perturbation + consistency exists |
| *Pre-trained Under Noise: robust bone fracture detection* (arXiv 2507.09731) | Abstract | ? | ✗ | ✗ | ✓ | Fracture robustness to noise via pre-training |

## 3. Verdict so far

* **Not new on their own:** teacher–student consistency under degradation (E1), foreground/background-specific perturbation or distillation (E2), adaptive per-instance consistency weights (SSMD), separate localisation distillation (Localization Distillation, CVPR 2022).
* **Possibly new:** E3 conditioned on E2 — *separate* localisation and subtype reliability weights derived from how each task responds to **region vs context** corruption, for fracture detection. No paper found does this.
* **Therefore ECR-Frac's novelty depends entirely on E3**, which is exactly what Gate ECR-G1 (region-vs-context diagnostic go/no-go) tests: if region and context corruption do not damage localisation and subtype differently, E3 has no basis and ECR-Frac should stop.
* **Open risk:** the two paywalled 2026 Scientific Reports papers (Xue et al.; Gu & Chen) must be read in full before ECR-Frac is locked.

## 4. Needed from you

Download the PDFs (university access) of:
1. Xue et al. 2026, Sci Rep, doi 10.1038/s41598-026-68627-y
2. Gu & Chen 2026, Sci Rep 16:35431, doi 10.1038/s41598-026-63984-0

and put them in `E:\PhD\Admitted\Research\Project 3\HBFMID\literature_pdfs\` (outside the GitHub repo, for copyright).
