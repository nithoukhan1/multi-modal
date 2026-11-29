# Round 2 report: 3-seed verdict for MF-YOLO (validation only)

**Date:** 2026-11-29 · **New runs:** B2 seeds 1–2, M1 seeds 1–2, A4, A5, W1 (seed 0) · **Raw data:** `experiments/results/<run>/` · **Summary script:** `scripts/summarize_runs.py`

## 1. Integrity (all 7 PASS)
Commit `d1229f4` (no code/config change since round 1's `8aa30a0`; only documents changed), Ultralytics 8.4.220, Tesla T4, 1,347/128/64 images, 200 epochs, unit tests passed, test set unused. Downloaded zip names say `_s0` for some seeds 1–2, but the receipts and executed notebooks confirm seeds 1 and 2.

## 2. MF-YOLO (M1) vs YOLO11n baseline (B2), 3 seeds

| Metric (validation) | B2 mean ± SD | M1 mean ± SD | Paired difference M1 − B2 [95% CI] |
|---|---|---|---|
| mAP50 | 0.913 ± 0.012 | 0.912 ± 0.013 | −0.001 [−0.006, +0.005] |
| **mAP50-95** | 0.507 ± 0.011 | 0.504 ± 0.009 | **−0.003 [−0.050, +0.044]** |
| Fracture macro mAP50-95 | 0.484 ± 0.011 | 0.484 ± 0.010 | −0.001 [−0.053, +0.052] |
| **Group mean AP50-95** | 0.390 ± 0.005 | 0.375 ± 0.018 | **−0.015 [−0.058, +0.027]** |
| Last-20-epoch mean mAP50-95 | 0.470 ± 0.003 | 0.470 ± 0.007 | 0.000 [−0.010, +0.010] |
| Recall | 0.875 ± 0.007 | 0.889 ± 0.022 | +0.015 [−0.025, +0.055] |

Per-class AP50-95 (3-seed means, M1 − B2): Transverse +0.033, Linear +0.033, Spiral +0.012, Transverse Displaced +0.010; Greenstick −0.041, Healthy −0.026, Oblique Displaced −0.021, Oblique −0.013, Segmental −0.011, Comminuted −0.007.

FracAtlas zero-shot AP50: B2 0.070 / 0.062 / 0.080; M1 0.057 / 0.082 / 0.053 (uninformative, as in round 1).

## 3. Diagnostic variants (seed 0)

| Run | mAP50-95 | Fracture macro | Group mean | Last-20 mean |
|---|---:|---:|---:|---:|
| M1 (full) s0 | 0.501 | 0.478 | 0.378 | 0.478 |
| A4 no logit adjustment | 0.497 | 0.465 | 0.367 | 0.481 |
| A5 no auxiliary loss | 0.494 | 0.471 | 0.381 | 0.471 |
| W1 tree only (YOLO9000-style) | 0.513 | 0.491 | 0.384 | 0.466 |
| R1 random grouping (round 1) | 0.494 | 0.465 | 0.352 | 0.477 |
| B2 baseline s0 | 0.517 | 0.490 | 0.396 | 0.474 |

None of the MF components, removed or kept, moves the result beyond the run-to-run noise (seed SD ≈ 0.01).

## 4. Verdict

* **MF-YOLO does not improve detection on HBFMID.** Across 3 seeds it is statistically indistinguishable from the plain YOLO11n head on every metric (paired differences ≈ 0, confidence intervals span ±0.05).
* **Success criterion 1 (M1 > B2) is not met.** Under the plan's G5 rule this is the "tied" branch, not a clear failure: MF costs nothing and matches the baseline, but there is no gain to publish as a method paper.
* The run-to-run noise on the 128-image validation set (seed SD ≈ 0.01 mAP50-95; epoch-to-epoch ≈ 0.01) means that **any method whose true gain on HBFMID is below ~2 points cannot be shown on this dataset alone**. This also applies to most published HBFMID "improvements", which report single runs.

## 5. Options (your decision)

| Option | What | Cost | Outlook |
|---|---|---|---|
| **A. One decisive low-data test (recommended)** | Structure sharing should matter most when data is scarce. Train B2 and M1 on fixed 25% and 50% subsets of the training families (`configs/subsets/`, all classes kept), 3 seeds each = 12 runs | ≈ 4–5 GPU-hours | If M1 beats B2 clearly at 25%/50%, the paper becomes "label-structure priors for data-efficient fracture subtype detection" (Q3/Q4 plausible). If not, go to B or C. |
| B. Pivot to another method idea | Re-open idea selection with the lesson that the effect must exceed ~2 points (e.g. LiteFracNet-type architecture extension, or a method evaluated also on a larger fracture dataset such as GRAZPEDWRI-DX) | 1–2 weeks of re-planning + new runs | Unknown; same noise problem on HBFMID |
| C. Rigorous benchmark / analysis paper | Multi-seed, multi-detector benchmark of HBFMID: seed and checkpoint-selection noise, long-tail baselines, structured heads (MF, WordTree, random), zero-shot failure on FracAtlas; argues that single-run gains on HBFMID are not reliable | ≈ 15–20 more GPU-hours (L1–L3, seeds) | Honest and useful; publishable in Q3/Q4 venues that accept methodological studies, but it is not a "novel method" paper |

Config files for option A are ready: `B2_yolo11n_flat_frac25`, `M1_mf_yolo11n_frac25`, `B2_yolo11n_flat_frac50`, `M1_mf_yolo11n_frac50` (seeds 0, 1, 2).
