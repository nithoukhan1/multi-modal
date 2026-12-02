# ECR-Frac go/no-go round (seed 0): ECR-M vs ECR-B03 vs ECR-B01

**Date:** 2026-12-02 · Codes: `docs/GLOSSARY.md` · Raw data: `experiments/results/ECR_M_ecr_frac_s0/`, `ECR_B03_uniform_consistency_s0/`, `ECR_B01_yolo11n_corruptaug_s*/`

## 1. Integrity (both runs PASS)
Commit `fe43c47`, Tesla T4, 200 epochs, seed 0, configs as registered (ECR-M: region/context/whole corruption, evidence weighting γ = 1, λ_loc = 1, λ_sub = 0.25; ECR-B03: whole-image corruption, uniform weights). Training time 1.20 h and 1.15 h (≈ 1.8× a baseline run). Test set unused.

## 2. Results (validation)

| Metric | YOLO11n plain-head baseline (B2), 3-seed mean | ECR-B01 corruption augmentation, seed 0 | ECR-B01, 3-seed mean ± SD | ECR-B03 uniform consistency, seed 0 | **ECR-M ECR-Frac, seed 0** |
|---|---:|---:|---:|---:|---:|
| Clean mAP50-95 (robustness script) | 0.488 | 0.503 | 0.505 ± 0.004 | 0.505 | **0.485** |
| Clean mAP50-95 (Ultralytics val) | 0.507 | 0.503 | 0.511 ± 0.007 | 0.508 | 0.518 |
| Seen-corruption mean mAP50-95 | 0.289 | 0.501 | 0.484 ± 0.017 | 0.474 | 0.481 |
| **Held-out-corruption mean mAP50-95** | 0.327 | 0.444 | 0.414 ± 0.026 | 0.425 | **0.396** |
| Held-out fracture localisation recall | 0.537 | 0.699 | 0.644 ± 0.062 | 0.695 | 0.621 |

ECR-M is below ECR-B01 on every held-out corruption family (e.g. motion blur severe 0.206 vs 0.264 mean; darkening severe 0.239 vs 0.257; JPEG severe 0.374 vs 0.382).

## 3. Go rule (fixed on 2026-12-01 before the runs)

| Condition | Required | Observed | Result |
|---|---|---|---|
| ECR-M ≥ ECR-B01 + 0.03 on held-out mean mAP50-95 | ≥ 0.444 (vs 3-seed mean 0.414) | 0.396 (−0.018 vs mean; −0.048 vs seed 0) | **FAIL** |
| ECR-M > ECR-B03 (uniform consistency) | > 0.425 | 0.396 | **FAIL** |
| Clean within 0.01 of ECR-B01 | ≥ 0.495 | 0.485 | **FAIL** |

**Verdict: NO-GO for ECR-Frac.** Region/context-conditioned, reliability-weighted consistency does not improve robustness beyond standard corruption augmentation, and the uniform consistency control is not better either. As with MF-YOLO, the result is recorded as a negative finding.

## 4. What the whole project has now established (evidence, 2026-11-28 → 2026-12-02)

1. Clean HBFMID scores differ by ~±0.01 mAP50-95 between seeds; method gains below ~2 points cannot be shown on this validation set (MF-YOLO and all controls tied with the baseline).
2. YOLO11n fracture detectors are extremely fragile to image degradation (mild noise: localisation recall 0.85 → 0.31).
3. Fracture evidence is local: corrupting only the fracture region (4.6% of the image) removes up to half of detections; a random patch of the same size has no effect; context also matters.
4. Standard corruption augmentation keeps 96% of clean accuracy under seen corruptions and 82% under held-out corruptions, without hurting clean accuracy.
5. Neither label-structure heads (MF-YOLO), uniform consistency (ECR-B03) nor region-conditioned consistency (ECR-Frac) improves on these baselines.

## 5. Options for the next step (decision needed)

| Option | What | Cost | Outlook |
|---|---|---|---|
| **A (recommended)** | **Robustness benchmark and analysis paper** on HBFMID: a corruption benchmark with seen/held-out corruptions, the region-vs-context diagnostic, multi-seed comparison of training strategies (plain, corruption augmentation, uniform consistency, ECR-Frac, MF-YOLO), FracAtlas zero-shot. Needs seeds 1–2 for ECR-B03 and ECR-M (4 runs, ~5 GPU-h), one final test-set evaluation, then writing | ~1 week of runs + 3 weeks writing | Honest, reproducible, useful; fits Q3/Q4 applied journals that accept methodological studies (e.g. Diagnostics, BMC Medical Imaging, Journal of Imaging Informatics in Medicine). Not a "new method" paper |
| B | One last method attempt: a training-only degradation-type predictor head (PDAD-style, ECR-B04, after Gu & Chen 2026) | ~1 day + 1 run | Even if it helps, the mechanism is Gu & Chen's, not ours |
| C | Restart idea selection for a new method | 2–3 weeks | Same small-effect problem on HBFMID unless a larger second dataset is added |
