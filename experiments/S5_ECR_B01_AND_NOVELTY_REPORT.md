# ECR-B01 results and Gate ECR-G2 (novelty lock) for ECR-Frac

**Date:** 2026-12-01 · Codes: `docs/GLOSSARY.md` · Raw data: `experiments/results/ECR_B01_yolo11n_corruptaug_s*/`, `experiments/ecr_frac/robust_val_B2_s*.json`

## Part A — ECR-B01 (YOLO11n plain-head baseline + standard corruption augmentation)

### A1. Integrity (3 runs PASS)
Commit `14f9eed`, Tesla T4, 200 epochs, seeds 0/1/2 in receipts, robustness and FracAtlas evaluations present. The corruption augmentation is visibly active in the training mosaics (`train_batch0.jpg`: noisy, blurred and low-contrast tiles). The local robustness numbers for the YOLO11n plain-head baseline (B2) match the Kaggle evaluation exactly (clean mAP50-95 0.4864 / 0.4866 / 0.4922 on both), so local and Kaggle measurements are comparable.

### A2. Results (validation, 3 seeds, mean ± SD; paired difference ECR-B01 − B2 with 95% CI)

| Metric | YOLO11n plain-head baseline (B2) | ECR-B01 corruption augmentation | Difference |
|---|---|---|---|
| Clean mAP50 (Ultralytics) | 0.913 ± 0.012 | 0.912 ± 0.012 | −0.001 [−0.061, +0.060] |
| Clean mAP50-95 (Ultralytics) | 0.507 ± 0.011 | 0.511 ± 0.007 | +0.004 [−0.039, +0.047] |
| Clean mAP50-95 (robustness script) | 0.488 ± 0.003 | 0.505 ± 0.004 | +0.016 [+0.013, +0.019] |
| **Seen corruptions** mean mAP50-95 (blur, noise, contrast, low resolution) | 0.289 ± 0.033 | **0.484 ± 0.017** | **+0.195 [+0.082, +0.309]** |
| Seen corruptions: relative robustness (corrupted / clean) | 0.59 | **0.96** | +0.37 |
| Seen corruptions: fracture localisation recall | 0.488 | 0.765 | +0.277 |
| **Held-out corruptions** mean mAP50-95 (JPEG, motion blur, darkening; never trained on) | 0.327 ± 0.009 | **0.414 ± 0.026** | **+0.087 [+0.001, +0.173]** |
| Held-out corruptions: relative robustness | 0.67 | 0.82 | +0.15 |
| Held-out corruptions: fracture localisation recall | 0.537 | 0.644 | +0.107 |

Largest remaining losses for ECR-B01 (mAP50-95, clean ≈ 0.505): motion blur severe 0.264, darkening severe 0.257, JPEG severe 0.382, darkening moderate 0.418.

### A3. Reading
1. **Standard corruption augmentation is a very strong baseline.** It removes almost all of the loss for the corruption types it was trained on (96% of clean accuracy kept) and does not hurt clean accuracy.
2. **The room left for ECR-Frac is on unseen corruptions**: ECR-B01 still loses ~18% under held-out corruptions (0.414 vs 0.505), concentrated in severe motion blur and darkening.
3. To be convincing with 3 seeds, ECR-Frac must improve the held-out mean mAP50-95 over ECR-B01 by roughly **≥ 0.03–0.04** (ECR-B01 seed SD = 0.026), and also beat a uniform-consistency control (ECR-B03) to show the region/context conditioning matters.

## Part B — Gate ECR-G2 (novelty lock) using the two 2026 Scientific Reports papers (full text read)

| Paper | What it actually does | Overlap with ECR-Frac |
|---|---|---|
| **Xue, Zhang, Zhao, Wang, Maimaiti, Zhang & Li (2026)**, *Robustness evaluation of YOLO-based fracture detection in low-quality radiographs*, Sci Rep (article in press), doi 10.1038/s41598-026-68627-y (concept code L03) | Evaluation study on FracAtlas (+ 993 in-house hip radiographs): CLAHE preprocessing, input resolution, an extra P2 head; 3 seeds; no synthetic corruption benchmark, no robustness training, no distillation/consistency | **None in mechanism.** Useful as related work (fracture robustness framing, 3-seed variability ±0.03–0.07 mAP50 on FracAtlas, CLAHE as a preprocessing baseline) |
| **Gu & Chen (2026)**, *Progressive degradation-aware distillation for robust indoor object detection*, Sci Rep 16:35431, doi 10.1038/s41598-026-63984-0 (concept code L04) | PDAD: YOLOv8 student on degraded images + a training-only degradation-parameter predictor (MSE to true blur/noise/JPEG parameters) + a GAN image-restoration branch; all auxiliary parts removed at inference; HomeObjects-3K with Real-ESRGAN degradations | **Partial (training-only auxiliary learning for degradation robustness, zero inference cost).** No region-vs-context treatment, no separate localisation/classification weighting, no teacher–student consistency on predictions, not medical |

Together with the earlier search (`notes/08_ECR_FRAC_NOVELTY_CHECK.md`: SSMD shared adaptive weight; Focal-and-Global distillation foreground/background features; Localization Distillation; contextual consistency learning CCL 2026), **no published work conditions prediction-level consistency on fracture-region vs context corruption with a localisation-focused reliability weight.**

**Gate ECR-G2: PASS (scoped).** The contribution must be stated as: *region-evidence-conditioned, localisation-focused consistency training for corruption-robust fracture detection, with zero inference cost*. Gu & Chen's PDAD should be cited and, ideally, its simplest component (a training-only degradation-parameter predictor) included as an additional baseline (proposed code ECR-B04).

## Part C — Recommended next step (needs your OK)

**Implement ECR-Frac in its narrowed form and run one decisive round (seed 0):**

| Code | Full name | Purpose |
|---|---|---|
| ECR-B03 | Uniform clean-vs-corrupted consistency (same corruptions as ECR-B01, whole image, equal weights) | Is it just consistency regularisation? |
| ECR-M | ECR-Frac: corruption applied to fracture region or context; localisation consistency weighted by region evidence; subtype term as ablation | The proposed method |
| ECR-B04 (optional) | Training-only degradation-parameter predictor (PDAD-style auxiliary head) | Strongest recent competitor idea |

**Design deviation to note:** instead of a separately trained frozen teacher, the clean view of the same model (gradient stopped) serves as the teacher. This halves the engineering, needs no extra weight files on Kaggle, and is standard in consistency training; it is recorded as a deviation from the original concept.

**Go/no-go rule (fixed now):** continue to 3 seeds only if ECR-M beats ECR-B01 on the held-out-corruption mean mAP50-95 by ≥ 0.03 **and** beats ECR-B03, with clean mAP50-95 no more than 0.01 below ECR-B01.

**Honest outlook:** ECR-B01 already recovers most of the robustness gap, so the remaining headroom (≈ 0.09 mAP50-95 on held-out corruptions) is real but modest. Estimated cost: ~2 days of implementation and tests, then ~3–4 GPU-hours for the round (consistency training runs ~1.5–2× slower).
