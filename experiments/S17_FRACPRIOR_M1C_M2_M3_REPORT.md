# S17 — FracPrior-YOLO (Fracture-Prior YOLO): M1c, M2 and M3 screening (3 seeds each)

Date: 2026-12-08. All 9 runs: commit 3b90fef, Tesla T4, Ultralytics 8.4.220, 300 epochs, from-scratch recipe of
`B2_yolo11n_scratch` (LiteFracNet protocol). Checked in every notebook: M1c "Transferred 493/499 items" from
`PRE_grazpedwri_fracture_harmonised_yolo11n_s0_best.pt`; M2 "YOLO11n-p2 … 2,668,008 parameters, 10.5 GFLOPs";
M3 `noise_box: {rel: 0.05, min_sigma: 0.5}`.

| Module (full name) | What changes vs the baseline YOLO11n |
|---|---|
| M1c — fracture-prior pretraining with box-style harmonisation | starting weights from GRAZPEDWRI-DX pretraining with boxes enlarged ×1.33 / ×1.19 |
| M2 — subtle-fracture scale path | extra stride-4 detection level (+2.9 % parameters, +60 % training time) |
| M3 — noise-aware box learning | Gaussian edge-distribution targets (σ = max(5 % of box side, 0.5 bin)) |

## 1. HBFMID official validation (128 images, 157 boxes)

Baseline = 5 identical YOLO11n runs: **90.8 ± 0.7 mAP50 (range 89.9–91.8), 50.4 ± 1.2 mAP50-95 (range 49.4–52.3)**.

| Run | mAP50 s0 / s1 / s2 | mAP50-95 s0 / s1 / s2 | Mean mAP50 / mAP50-95 | Δ vs baseline mean | Recall |
|---|---|---|---|---|---|
| Baseline YOLO11n (`B2_yolo11n_scratch`) | 89.9 / 91.8 / 90.6 | 51.0 / 52.3 / 49.4 | 90.8 / 50.4 (5 runs) | — | 83.2 |
| M1c | 91.8 / 91.8 / 89.3 | 50.5 / 48.4 / 48.3 | 91.0 / 49.1 | **+0.2 / −1.4** | 87.0 |
| M2 | 88.6 / 90.2 / 90.4 | 48.8 / 49.3 / 50.3 | 89.7 / 49.5 | **−1.0 / −0.9** | 85.2 |
| M3 | 90.6 / 90.0 / 88.3 | 50.1 / 49.4 / 49.7 | 89.6 / 49.7 | **−1.1 / −0.7** | 83.3 |
| (earlier) M1 — full transfer | 90.6 / 91.7 / 91.6 | 49.7 / 49.6 / 47.8 | 91.3 / 49.0 | +0.5 / −1.4 | 87.7 |
| (earlier) M1b — fresh box branch | 92.0 / 86.5 / 90.5 | 49.4 / 49.6 / 47.1 | 89.7 / 48.7 | −1.1 / −1.7 | 86.6 |

Same-seed paired differences (vs `B2_yolo11n_scratch` s0–s2), mAP50-95: M1c −0.5, −3.9, −1.1; M2 −2.2, −2.9, +0.9;
M3 −0.9, −2.9, +0.3. None is significant (paired p 0.22–0.35), and none is positive on average.

Smoother indicator (mean of the last 20 epochs, not the selected best checkpoint), mAP50 / mAP50-95:
baseline 91.0 / 48.1; M1c 90.9 / 45.6; M2 89.9 / 47.4; M3 90.6 / 46.8. Same order: the baseline is best.

**Decision (pre-registered rule: positive mean gain in both metrics, official mean not lowered): M1c, M2 and M3 are
not kept.**

## 2. Per class (AP50-95, baseline 5 runs → module 3 runs)

| Class (val boxes) | Baseline | M1c | M2 | M3 |
|---|---|---|---|---|
| Transverse Displaced (65) | 32.2 | 32.1 | 28.4 | 32.1 |
| Oblique Displaced (30) | 45.2 | 42.3 | 43.5 | **46.3** |
| Comminuted (15) | 46.0 | **50.4** | 44.1 | 44.8 |
| Transverse (14) | 52.0 | 48.3 | 48.9 | **54.0** |
| Greenstick (10) | 22.5 | 20.0 | 20.6 | 20.4 |
| Healthy (7) | 73.9 | 70.0 | 74.1 | 72.3 |
| Oblique (7) | 61.9 | 59.8 | 60.8 | 58.6 |
| Spiral (5) | 47.3 | 47.8 | **49.9** | 44.0 |
| Segmental (3) | 77.1 | 80.0 | **83.7** | 78.0 |
| Linear (1) | 46.1 | 40.0 | 41.0 | 46.7 |

M2's stride-4 level did not help the small, subtle classes it targeted (Greenstick 22.5 → 20.6, Transverse Displaced
32.2 → 28.4). Note: HBFMID images are 640 × 640 at source, so a finer level adds no new pixels.

## 3. FracAtlas (zero-shot) fracture AP50

Baseline 3.3 (2.7, 5.4, 3.4, 2.3, 2.7) · M1 9.3 · M1b 8.7 · **M1c 7.0** (7.5, 7.7, 5.9) · M2 3.8 · M3 4.1.
Harmonising GRAZPEDWRI-DX boxes to HBFMID's (larger) style lowered the FracAtlas gain (9.3 → 7.0) and did not
recover HBFMID mAP50-95. So the pretraining's mAP50-95 cost is not mainly box style; pretrained starts converge fast
(epoch 50: 77.0 vs 45.5 mAP50) and plateau lower in mAP50-95.

## 4. All method variants so far (from scratch, official validation)

19 variants from four method families (MF-YOLO morphology-factorized head, FracEvi-YOLO fracture evidence,
FracEdge-YOLO edge precision, FracPrior-YOLO): mean difference from the baseline mean −0.8 mAP50 / −1.2 mAP50-95;
5 of 19 above the baseline mean in mAP50, 2 of 19 in mAP50-95, **none in both**, none above the best baseline run in either
metric. Table and figure: `scripts/all_results_table.py`, `experiments/figures/all_runs_vs_noise.png`.

## 5. What this means

1. On HBFMID's official validation set, the standard YOLO11n recipe has not been beaten by any of 19 targeted changes,
   and run-to-run spread (2.9 mAP50-95 between identical runs) is larger than any effect these changes produce.
2. The one effect that is large and repeats in every seed is **cross-dataset generalisation from fracture-prior
   pretraining** (FracAtlas AP50 × 2.1–2.8, recall + 4–5 points), at a cost of about 1.4 mAP50-95 on HBFMID.
3. A decision on the paper's direction is needed (see the thread message).
