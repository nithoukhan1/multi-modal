# Stage S1–S2 report: go / no-go (seed 0)

**Date:** 2026-11-28 · **Runs:** B1, B2, B3, H1, M1, R1 (seed 0, 200 epochs) · **Raw data:** `experiments/results/<run>/`
**Verdict:** **Weak signal → not "go", not "no-go".** Following the plan's G5 rule for a weak signal: add seeds 1–2 for B2 and M1, plus one validation-only diagnostic round (A4, A5, W1), then decide.
The protocol (with or without the metric change in `PROTOCOL.md` §7b) is still awaiting your approval; this report shows both metric definitions.

## 1. Integrity check (all 6 runs PASS)

| Check | Result |
|---|---|
| Code version | all at commit `8aa30a0` |
| Software | Ultralytics 8.4.220, PyTorch 2.11.0+cu130 |
| Hardware | Tesla T4 (session had 2 GPUs, training used device 0 only) |
| Data | 1,347 / 128 / 64 images in every run; FracAtlas 4,083 images found |
| Unit tests | 33 passed in every run |
| Training | 200 epochs completed in every run; no smoke runs; configs match registry |
| Test set | not used |
| Time per run | YOLO11n ≈ 0.62–0.66 h, YOLOv8n 0.56 h, YOLO11s 1.05 h (faster than planned: the full plan needs ≈ 35 GPU-hours, not 50–70) |

## 2. Validation results (best checkpoint, seed 0)

| Run | mAP50 | mAP50-95 | Fracture macro mAP50-95 | Group AP50-95 (simple / multi / incomplete) | Group mean | P | R |
|---|---:|---:|---:|---|---:|---:|---:|
| B1 YOLOv8n flat | **0.920** | 0.501 | 0.482 | 0.386 / 0.535 / 0.191 | 0.371 | 0.941 | 0.889 |
| **B2 YOLO11n flat** | 0.910 | **0.517** | **0.490** | 0.395 / 0.543 / 0.249 | **0.396** | 0.869 | 0.873 |
| B3 YOLO11s flat | 0.911 | 0.508 | 0.482 | 0.376 / 0.555 / 0.235 | 0.389 | 0.933 | 0.898 |
| H1 flat + aux group | 0.902 | 0.500 | 0.469 | 0.369 / 0.514 / 0.214 | 0.366 | 0.849 | 0.868 |
| **M1 MF-YOLO** | 0.907 | 0.501 | 0.478 | 0.366 / 0.551 / 0.217 | 0.378 | 0.925 | 0.895 |
| R1 random grouping | 0.904 | 0.494 | 0.465 | 0.380 / 0.438 / 0.240 | 0.352 | 0.839 | 0.859 |

Group validation support: simple 121 boxes, multifragmentary 18, incomplete 11, healthy 7.

## 3. How noisy is a single "best checkpoint"?

Validation mAP50-95 jumps by about ±0.01 from one epoch to the next (128 images). The best checkpoint is the maximum of a noisy curve. The **mean of the last 20 epochs** is a steadier summary:

| Run | Best-checkpoint mAP50-95 (epoch) | Mean of last 20 epochs |
|---|---|---:|
| B2 | 0.517 (epoch 105, a single spike; epoch 100 = 0.454) | 0.474 ± 0.005 |
| **M1** | 0.501 (epoch 149) | **0.478 ± 0.005** |
| R1 | 0.494 (epoch 118) | 0.477 ± 0.006 |
| H1 | 0.500 (epoch 129) | 0.474 ± 0.007 |
| B1 | 0.500 (epoch 77) | 0.466 ± 0.004 |
| B3 | 0.507 (epoch 95) | 0.456 ± 0.007 |

**Reading:** the 1.6-point best-checkpoint gap between B2 and M1 is within this noise. On the steadier summary all YOLO11n variants are tied (0.474–0.478).

## 4. Against the success criteria (seed 0 only; criteria need 3 seeds)

| Criterion | Seed 0 | Status |
|---|---|---|
| 1. M1 > B2 on the main metric | No, under both definitions (−1.6 mAP50-95; −1.2 fracture macro; −1.8 group mean). Tied on last-20-epoch mean. | Not met |
| 2. M1 > R1 (clinical vs random grouping) | Yes on every main metric (+0.7 mAP50-95, +1.3 fracture macro, +2.6 group mean); clearest in the multifragmentary group (0.551 vs 0.438) | Met (1 seed) |
| 3. M1 ≥ best of L1–L3, H1 | M1 > H1; L1–L3 not run yet | Partial |
| 4. No harm (mAP50 ≥ B2 − 0.5) | 0.907 vs 0.910 (−0.3) | Met |
| 5. FracAtlas | See §5: uninformative | Not usable |
| 7. M1 > W1 | not run yet | — |

**Other observations**
* M1 has the best precision/recall operating point among YOLO11n models (P 0.925, R 0.895 vs B2 0.869 / 0.873) and the highest Comminuted AP50 (0.889 vs 0.845).
* M1 loses most on Spiral (0.412 vs 0.477) and Healthy (0.710 vs 0.759) AP50-95; both are at the box-precision level (AP50 is 1.000 for both models).
* Displacement accuracy is at ceiling for every model (64–68 of 64–68 transverse, 30–36 of 31–36 oblique boxes correct) — this metric cannot separate models on HBFMID and should be dropped as a criterion (keep as a descriptive table).

## 5. FracAtlas zero-shot

| Run | AP50 | AP50-95 | False positives per normal image | Image sensitivity | Image specificity |
|---|---:|---:|---:|---:|---:|
| B1 | 0.076 | 0.016 | 0.021 | 0.119 | 0.980 |
| B2 | 0.070 | 0.020 | 0.041 | 0.172 | 0.961 |
| B3 | 0.074 | 0.016 | 0.012 | 0.085 | 0.988 |
| H1 | 0.070 | 0.014 | 0.013 | 0.123 | 0.987 |
| M1 | 0.057 | 0.011 | 0.032 | 0.110 | 0.970 |
| R1 | 0.078 | 0.018 | 0.045 | 0.134 | 0.959 |

All models detect almost no FracAtlas fractures without fine-tuning (AP50 ≈ 0.06–0.08; sensitivity 9–17%). Zero-shot transfer from HBFMID to FracAtlas does not work for any model, so it cannot show a difference between methods. **Recommendation:** drop zero-shot FracAtlas as a success criterion; report it as a limitation of HBFMID-trained detectors, or replace it later by a fine-tuning experiment on FracAtlas's official split (decide after the next round).

## 6. Decision and next runs (≈ 4.5 GPU-hours)

Weak-signal branch of gate G5:

| Run | Why |
|---|---|
| B2 seeds 1, 2 | Seed variance of the baseline |
| M1 seeds 1, 2 | Seed variance of MF-YOLO; paired comparison with B2 |
| A4 (τ = 0) seed 0 | Does the long-tail correction hurt? (Spiral/Healthy box quality) |
| A5 (λ_a = 0) seed 0 | Do the auxiliary losses hurt? |
| W1 (tree only) seed 0 | Is the plain YOLO9000-style product better or worse? |

**After these 7 runs:**
* If M1 (or the best of A4/A5 chosen on validation) is ≥ B2 on the 3-seed mean and > R1 → continue the full plan.
* If MF is tied with B2 but consistently > R1 → the paper's claim narrows to "clinical structure beats arbitrary sharing at equal cost, with better precision/recall operating points"; we discuss whether that is enough for your target journal.
* If MF is consistently below B2 → stop MF and decide between the reserve ideas (I4, I5) or an analysis-style paper.

Proposed addition to the protocol: also report the **mean validation mAP50-95 over the last 20 epochs** as a stability summary next to the best checkpoint.
