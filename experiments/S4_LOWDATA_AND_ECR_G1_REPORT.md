# Low-data verdict for MF-YOLO and Gate ECR-G1 for ECR-Frac

**Date:** 2026-11-30 · **Raw data:** `experiments/results/*_frac25_*`, `*_frac50_*`, `experiments/ecr_frac/` · Codes are explained in `docs/GLOSSARY.md`.

---

## Part A — MF-YOLO (morphology-factorized head) in the low-data test

### A1. Integrity (all 12 runs PASS)
Commit `963c56b`, Tesla T4, 200 epochs, seeds 0/1/2 confirmed in receipts. Training subsets: 360 images (25% of training source families) and 660 images (50%), every class present; validation unchanged (128 images); test set unused.

### A2. Results (validation, 3 seeds, mean ± SD; paired difference MF-YOLO − baseline with 95% CI)

| Training data | Metric | YOLO11n plain-head baseline (B2) | MF-YOLO (M1) | Difference |
|---|---|---|---|---|
| 25% | mAP50-95 | 0.151 ± 0.002 | 0.151 ± 0.005 | −0.000 [−0.014, +0.014] |
| 25% | Fracture-class average mAP50-95 | 0.155 ± 0.001 | 0.161 ± 0.009 | +0.006 [−0.014, +0.026] |
| 25% | Group average AP50-95 | 0.192 ± 0.011 | 0.172 ± 0.045 | −0.020 [−0.127, +0.087] |
| 25% | Last-20-epoch mean mAP50-95 | 0.128 ± 0.006 | 0.120 ± 0.004 | −0.008 [−0.016, −0.000] |
| 50% | mAP50-95 | 0.328 ± 0.012 | 0.324 ± 0.006 | −0.004 [−0.030, +0.021] |
| 50% | Fracture-class average mAP50-95 | 0.308 ± 0.006 | 0.309 ± 0.004 | +0.001 [−0.024, +0.026] |
| 50% | Group average AP50-95 | 0.293 ± 0.010 | 0.273 ± 0.009 | −0.020 [−0.067, +0.027] |
| 50% | Last-20-epoch mean mAP50-95 | 0.288 ± 0.011 | 0.296 ± 0.014 | +0.008 [−0.047, +0.062] |

### A3. Verdict
MF-YOLO gives **no advantage with less data either** (all differences within ±0.01 except a small loss in group AP). Together with the full-data result (0.504 vs 0.507), **MF-YOLO is stopped as the main method.** The negative result is kept on record (it can appear as a documented finding in a later paper).

---

## Part B — ECR-Frac (evidence-conditioned region/context consistency): training-free diagnostics

### B1. Setup
* Models: the three YOLO11n plain-head baseline (B2) checkpoints, seeds 0, 1, 2 (verified distinct files; seeds read from the checkpoints).
* Data: the 128 validation images (121 contain fractures, 150 fracture boxes); test set unused.
* Corruptions (4 families × 3 strengths): blur (Gaussian σ 1.5/3/6 px), noise (σ 0.03/0.06/0.12), low contrast (keep 70/50/30%), low resolution (÷2/÷4/÷8).
* Where applied: whole image (D01, whole-image corruption diagnostic) or only the fracture region (boxes + 10% margin, 4.6% of the image), only the surrounding context (95.4%), or a random patch with the same box sizes (4.5%, essentially no overlap with fractures) (D02, region vs context vs random-patch diagnostic).
* Measured: fracture localisation recall (box found with IoU ≥ 0.5 at the validation operating threshold) and subtype accuracy among the found boxes.

### B2. Clean baseline (D00, clean validation diagnostic; mean of 3 seeds)
mAP50-95 0.488; fracture localisation recall 0.849; subtype accuracy among localised fractures 0.976.

### B3. Localisation recall under corruption (mean of 3 seeds; clean = 0.849)

| Corruption | Whole image | Fracture region only | Context only | Random patch (same area) |
|---|---:|---:|---:|---:|
| blur moderate | 0.560 | 0.624 | 0.782 | 0.844 |
| blur severe | 0.120 | 0.162 | 0.611 | 0.847 |
| noise mild | 0.311 | 0.489 | 0.649 | 0.842 |
| noise moderate | 0.029 | 0.124 | 0.376 | 0.842 |
| contrast moderate | 0.767 | 0.484 | 0.556 | 0.831 |
| contrast severe | 0.542 | 0.196 | 0.393 | 0.836 |
| low resolution moderate | 0.760 | 0.762 | 0.813 | 0.847 |
| low resolution severe | 0.318 | 0.440 | 0.689 | 0.844 |

Subtype accuracy among the fractures that are still found stays **0.95–0.99** in almost every condition (it drops only when very few boxes are found, e.g. severe noise on the region).

### B4. Gate ECR-G1 (region-vs-context go/no-go), rule fixed on 2026-11-30 before these runs

| Seed | (a) Region hurts more than random patch (≥ 0.03 needed) | (b) Region vs context differ in localisation-vs-subtype damage (\|D\| ≥ 0.03, same sign) |
|---|---:|---:|
| 0 | 0.482 | −0.201 |
| 1 | 0.474 | −0.242 |
| 2 | 0.516 | −0.226 |

**Gate ECR-G1: PASS** (both conditions, all 3 seeds, far above the 0.03 threshold).

### B5. What the diagnostics actually show (important for the design)
1. **Fracture evidence is local and decisive.** Corrupting only the 4.6% of the image around the fractures removes up to half of the detections; corrupting a random patch of the same size does almost nothing (recall 0.83–0.85). So the effect is not a masking artefact.
2. **Context also matters for localisation.** Corrupting everything except the fracture still loses 3–47 points of recall, so the detector uses surrounding anatomy.
3. **Localisation is fragile, subtype recognition is not.** Once a fracture is found, its subtype is right 95–99% of the time under almost every corruption. The difference that passed condition (b) comes from localisation, not from subtype errors.
4. **The baseline is extremely sensitive to noise.** Even mild noise (σ 0.03) on the whole image drops recall from 0.85 to 0.31 and mAP50-95 from 0.49 to 0.17. Robustness gains of many points are therefore possible and measurable, unlike the ~1-point differences on clean HBFMID.

### B6. Consequences for ECR-Frac
* **Go**, but with a **narrowed design**: the reliability weighting should focus on **localisation/detection consistency conditioned on fracture-region vs context evidence**; a separate subtype weight has little to act on (subtype accuracy is near ceiling). The subtype term stays as an ablation, not as the core claim.
* The paper's main metric becomes **corruption robustness** (mean mAP50-95 and localisation recall over the corruption families/strengths), with clean mAP as a no-harm check.
* ECR-Frac must beat two strong, cheap baselines that are needed anyway: **ECR-B01 (YOLO11n trained with standard corruption augmentation)** and **ECR-B03 (uniform clean-vs-corrupted consistency without region conditioning)**. If plain corruption augmentation already closes most of the gap, the room for ECR-Frac is small — this is the next decisive test.
* Novelty (Gate ECR-G2) is still open until the two paywalled 2026 Scientific Reports papers are read (Xue et al.; Gu & Chen).

## Part C — Robustness benchmark of the current baseline (added 2026-11-30)

`src/ecr_frac/robustness.py` on the validation set, YOLO11n plain-head baseline (B2), 3 seeds, whole-image corruptions, 3 strengths each.
Seen families (also used by the ECR-B01 corruption-augmentation training): blur, noise, low contrast, low resolution. Held-out families (never used in training): JPEG compression, motion blur, darkening (gamma).

| Summary (mean ± SD over 3 seeds) | Value |
|---|---|
| Clean mAP50-95 (this script) | 0.488 ± 0.003 |
| Seen corruptions: mean mAP50-95 | 0.289 ± 0.033 |
| Seen corruptions: relative robustness (corrupted / clean) | 0.59 |
| Held-out corruptions: mean mAP50-95 | 0.327 ± 0.009 |
| Held-out corruptions: relative robustness | 0.67 |
| Seen corruptions: mean fracture localisation recall | 0.488 |

The baseline loses about 40% of its accuracy under the seen corruptions and about 33% under the held-out ones. This is the gap that ECR-B01 (corruption augmentation) and later ECR-Frac must close; the seed-to-seed spread (±0.03) is the noise level to beat.
