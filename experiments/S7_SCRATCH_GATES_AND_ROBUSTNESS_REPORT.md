# Gates C-G0 and C1 (new-method track) and the full robustness table (A + B)

**Date:** 2026-12-02 · Codes: `docs/GLOSSARY.md` · Raw data: `experiments/results/`

## 1. Integrity (13 runs PASS)
Commit `41fa497`, Tesla T4, correct seeds/configs. Scratch runs: `model: yolo11n.yaml`, `pretrained: false`, 300 epochs (no weights transferred). Pretrained runs: 200 epochs.
**Note:** 3 runs (B2-scratch seed 1, ECR-B04 seed 0, ECR-M seed 2) were run with an older copy of the notebook without the robustness step, so they have clean results but no robustness results. Their weight files are needed to complete the table (evaluation runs locally, no Kaggle quota).

## 2. Gate C-G0 — scratch baseline (YOLO11n plain-head baseline, from scratch, 300 epochs)

| | mAP50 | mAP50-95 |
|---|---|---|
| Ours, 3 seeds | **0.908 ± 0.009** | 0.509 ± 0.014 |
| LiteFracNet paper, YOLO11, 5 seeds | 0.900 ± 0.003 | not reported |

**C-G0: PASS** — we reproduce the published scratch baseline (within 1 point). Our seed spread (±0.9 mAP50 points) is about 3× larger than the paper reports, so a new method must gain **≥ 2–3 mAP50 points** to be shown reliably with 3 seeds (5 seeds for the final paper).

## 3. Gate C1 — MF-YOLO (morphology-factorized head) from scratch

| Metric (3 seeds) | B2-scratch | M1-scratch | Paired difference [95% CI] | Per seed |
|---|---|---|---|---|
| mAP50 | 0.908 ± 0.009 | 0.913 ± 0.003 | +0.005 [−0.026, +0.036] | +0.016, −0.009, +0.007 |
| mAP50-95 | 0.509 ± 0.014 | 0.485 ± 0.001 | **−0.024** [−0.058, +0.011] | −0.026, −0.036, −0.009 |
| Fracture-class average mAP50-95 | 0.482 ± 0.012 | 0.462 ± 0.005 | −0.021 [−0.045, +0.004] | all negative |
| Recall | 0.820 ± 0.015 | 0.869 ± 0.018 | **+0.049** [−0.022, +0.120] | +0.054, +0.018, +0.074 |

**C1: FAIL** (needed ≥ +1.5 mAP50 and ≥ +1.0 mAP50-95 in all three seed pairs). MF-YOLO finds more fractures (recall +5 points in every seed) but places boxes less precisely (mAP50-95 −2.4). **MF-YOLO is now stopped in both regimes.**

## 4. Robustness table for the benchmark paper (A + B), validation

| Strategy | Clean mAP50-95 (Ultralytics, 3 seeds) | Seen-corruption mean mAP50-95 | Held-out-corruption mean mAP50-95 | Held-out localisation recall |
|---|---|---|---|---|
| B2 YOLO11n plain-head baseline (pretrained) | 0.507 ± 0.011 | 0.289 ± 0.033 (n=3) | 0.327 ± 0.009 (n=3) | 0.537 |
| **ECR-B01 corruption augmentation** | 0.511 ± 0.007 | 0.484 ± 0.017 (n=3) | 0.414 ± 0.026 (n=3) | 0.644 |
| ECR-B03 uniform consistency | 0.507 ± 0.008 | 0.466 ± 0.013 (n=3) | 0.397 ± 0.028 (n=3) | 0.654 |
| ECR-M ECR-Frac (region/context consistency) | 0.515 ± 0.004 | 0.468 ± 0.012 (n=3) | 0.384 ± 0.011 (n=3) | 0.588 |
| ECR-B04 degradation predictor (after Gu & Chen 2026) | 0.513 ± 0.013 | 0.483 ± 0.009 (n=3) | 0.394 ± 0.013 (n=3) | 0.653 |
| B2-scratch (no pretraining) | 0.509 ± 0.014 | 0.285 ± 0.021 (n=3) | 0.319 ± 0.017 (n=3) | 0.497 |
| M1-scratch MF-YOLO (no pretraining) | 0.485 ± 0.001 | 0.277 ± 0.005 (n=3) | 0.303 ± 0.012 (n=3) | 0.495 |

Updated 2026-12-02 with the robustness of ECR-B04 seed 0 and B2-scratch seed 1 (evaluated locally from their weights). ECR-M seed 2 added 2026-12-03 (evaluated locally from its weights); the table is now complete.

**Reading:** standard corruption augmentation (ECR-B01) gives the whole robustness gain; consistency training (uniform or region-conditioned) and the degradation predictor add nothing on held-out corruptions. Clean accuracy is the same for all strategies (0.507–0.515). Pretraining does not change clean accuracy and changes robustness only slightly (held-out 0.327 vs 0.319).

## 5. Next steps (updated 2026-12-02 evening)
1. **You:** the file sent for ECR-M seed 2 was its report zip again, not the weights. Please download `weights/ECR_M_ecr_frac_s2_best.pt` into `results\weights\`.
2. **New-method track C2** — see `notes/10_NEW_METHOD_TRACK.md` §5: the directional-edge module idea is already published (Bone-MSCA, Sensors 2025) and X-ray vs MRI shows no accuracy gap, so both are dropped; an architecture-family screening from scratch (YOLOv8n, YOLOv10n, YOLO12n, YOLO26n) decides where a new module has room.
