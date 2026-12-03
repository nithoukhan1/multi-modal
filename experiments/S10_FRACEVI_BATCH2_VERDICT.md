# S10 — FracEvi-YOLO (Fracture Evidence-aware YOLO), Batch 2 (seed 1) and screening verdict

Date: 2026-12-03. Runs: FE_BD, FE_D, FE_C at seed 1 (code commit `24d06c3`, half-precision fix included; all three
finished with full reports). Baseline = YOLO11n from scratch (B2 scratch), paired by seed. Validation split only.

## 1. Paired results

| Run | Seed | mAP50 | mAP50-95 | Δ mAP50 | Δ mAP50-95 | Recall | Seen corruption | Held-out corruption |
|---|---|---|---|---|---|---|---|---|
| YOLO11n | 0 | 0.899 | 0.510 | — | — | 0.809 | 0.301 | 0.317 |
| YOLO11n | 1 | 0.918 | 0.523 | — | — | 0.837 | 0.291 | 0.338 |
| FE_BD (B gated fusion + D evidence) | 0 | 0.923 | 0.492 | +2.4 | −1.8 | 0.888 | 0.298 | 0.328 |
| FE_BD | 1 | 0.909 | 0.515 | −0.9 | −0.8 | 0.859 | 0.303 | 0.326 |
| FE_D (evidence head) | 0 | 0.891 | 0.496 | −0.8 | −1.4 | 0.851 | 0.274 | 0.306 |
| FE_D | 1 | 0.904 | 0.494 | −1.4 | −2.9 | 0.852 | 0.298 | 0.317 |
| FE_C (box-quality head) | 0 | 0.896 | 0.505 | −0.3 | −0.5 | 0.880 | — | — |
| FE_C | 1 | 0.883 | 0.512 | −3.5 | −1.1 | 0.819 | 0.268 | 0.323 |

Two-seed mean differences (gate: ≥ +1.0 mAP50 **and** mAP50-95 not lower):

| Variant | Δ mAP50 | Δ mAP50-95 | Gate |
|---|---|---|---|
| FE_BD | +0.75 | −1.3 | **FAIL** |
| FE_D | −1.1 | −2.15 | **FAIL** |
| FE_C | −1.9 | −0.8 | **FAIL** |

Seed 0 already showed: full model −5.0 mAP50-95, Module A (as built) −2.5 (`S9_FRACEVI_BATCH1_REPORT.md`).

## 2. Verdict

**FracEvi-YOLO fails the screening gate and is stopped.** B + D's seed-0 gain did not repeat (the sign flipped at
seed 1), so it was seed noise. Robustness of B + D equals the baseline (held-out 0.327 vs 0.328).

## 3. What all five method attempts now show (MF-YOLO, ECR-Frac, FEH, architecture families, FracEvi-YOLO)

1. **No architecture or head change beats YOLO11n from scratch beyond the seed spread** (± 0.9 mAP50, ± 1.4 mAP50-95)
   under paired seeds. Model families also lie within ± 1.3 mAP50.
2. **A recurring pattern:** changes raise recall but loosen boxes (MF-YOLO recall +5 / mAP50-95 −2.4; FE_BD and FE_D
   recall +1.5 to +8 / mAP50-95 lower).
3. **Localisation at high overlap is the bottleneck, not finding fractures.** For YOLO11n seed 1, all fracture boxes
   pooled as one class reach AP50 0.896 but AP50-95 only 0.409. Fractures are found; their box edges are not
   reproduced precisely, probably because fracture extents are ambiguous to annotate.
4. **Only data-side changes have produced large effects** (corruption augmentation: held-out corruption mAP50-95
   0.414 vs 0.327).

## 4. Rethink (decision for the project owner)

* **R1. Reproduce LiteFracNet's cross-scale neck** (its largest reported single gain, +2.5 mAP50) under our protocol,
  2 paired seeds. Cheap (2 Kaggle runs) and decisive: if it reproduces, an improved neck becomes the method;
  if not, published single-run gains on HBFMID are not reproducible and module stacking is closed.
* **R2. Box-boundary-ambiguity method** targeting the measured bottleneck (point 3): learn box edges as uncertain
  rather than fixed (e.g. boundary-uncertainty-aware regression, edge-level label smoothing in the distribution
  loss). Directly aimed at mAP50-95, the metric every attempt lost.
* **R3. Data-centric method**: domain-specific pretraining of the YOLO11n backbone on unlabelled X-rays
  (FracAtlas and other public sets), or a learned fracture-aware augmentation. Largest expected effect on a
  1,347-image training set; novelty must be checked.
