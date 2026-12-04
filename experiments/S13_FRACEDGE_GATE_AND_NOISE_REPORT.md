# S13 — FracEdge-YOLO (Fracture Edge-precise YOLO): two-seed gate, and the noise limit of HBFMID validation

Date: 2026-12-04. Code commit `eca0be5`. YOLO11n from scratch, 300 epochs, official validation split (128 images).

## 1. Per-seed reference (rule fixed in S12 before these results)

| Seed | Standard YOLO11n | Control (our code, modules off) | Reference (mean) |
|---|---|---|---|
| 0 | 0.899 / 0.510 | 0.904 / 0.500 | 0.902 / 0.505 |
| 1 | 0.918 / 0.523 | 0.913 / 0.494 | 0.916 / 0.509 |

(mAP50 / mAP50-95)

## 2. Gate (two-seed mean ≥ +1.0 mAP50-95, mAP50 not lower by > 0.5)

| Variant | Seed 0 (Δ mAP50 / Δ mAP50-95) | Seed 1 | Two-seed mean | Gate |
|---|---|---|---|---|
| M34: border refinement head + high-precision box loss | +1.7 / +0.8 | −3.0 / −0.05 | −0.6 / **+0.4** | **FAIL** |
| Full: M1 + M2 + M3 + M4 | +1.2 / +0.1 | −1.3 / −1.4 | 0.0 / **−0.6** | **FAIL** |
| M3 alone: border refinement head (seed 0 only) | +0.1 / −0.2 | — | — | neutral |

Last-20-epoch means are below the reference for both (M34 0.473 / 0.479 vs 0.484 / 0.489). M34's robustness at seed 1
(0.295 held-out) is below the reference (0.321). **FracEdge-YOLO does not pass and is stopped.**

## 3. The decisive finding: how noisy is one HBFMID result?

Five runs of the *identical* YOLO11n model (three standard, two control):

| | Values | Mean | Standard deviation | Range |
|---|---|---|---|---|
| mAP50-95 | 0.510, 0.523, 0.494, 0.500, 0.494 | 0.504 | **0.012** | **2.9 points** |
| mAP50 | 0.899, 0.918, 0.906, 0.904, 0.913 | 0.908 | 0.007 | 1.9 points |

* At seed 1, the same model gave 0.523 and 0.494 — **2.9 points apart with nothing changed.**
* 23 runs of our method variants (all families, from scratch): mean 0.497 ± 0.010; none above the best identical-model run.
* Seeds needed per arm to detect a real gain with 80% power (two-sided 5%): **+1 point → 24 seeds; +2 → 6; +3 → 3.**

**Meaning:** on the 128-image HBFMID validation split, a realistic architecture gain (≈ 1 point mAP50-95) cannot be
shown with a feasible number of runs, and single-run gains of 1–3 points reported in the literature are within the
noise of an unchanged model. Every module we built (MF-YOLO, FracEvi-YOLO, FracEdge-YOLO; about 20 variants) lies
inside this noise band. The limiting factor is the evaluation (and likely annotation consistency: M3's edge
corrections stayed near zero), not a lack of ideas.

## 4. Where a method can show a large, measurable effect

| Target | Current YOLO11n | Headroom | Evaluation noise |
|---|---|---|---|
| HBFMID validation accuracy | 0.504 ± 0.012 mAP50-95 | small (no variant beat it) | high (128 images) |
| Robustness to image degradation | held-out corruptions 0.32 | shown large: augmentation alone gave +9 points | moderate |
| **Generalisation to another hospital's X-rays (FracAtlas, 4,083 images)** | zero-shot fracture AP50 ≈ 0.03–0.05 (0.10 at 1280 px) | **very large** | **low (31× more images)** |

Recommendation: re-target the method paper to **cross-dataset generalisation of lightweight fracture detection**
(train on HBFMID, test on FracAtlas without retraining), with HBFMID accuracy kept non-inferior. Design follows after
a local feasibility check of what causes the FracAtlas gap (scale, contrast/acquisition style, anatomy, box
conventions).
