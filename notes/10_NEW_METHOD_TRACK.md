# 10 — New-method track (option C) and the combined A + B robustness track

**Date:** 2026-12-02 · **Your decision:** run A (robustness benchmark) and B (degradation predictor) together, but the final goal is C: a **new-method article on HBFMID** for an SCI JCR Q2/Q3 journal. Codes: `docs/GLOSSARY.md`.

## 1. The key lesson that shapes option C

* Every method we tested so far was trained from **COCO-pretrained** weights. In that setting all YOLO11n variants end up within ±0.01 mAP50-95 of each other, so no head or training trick can show a clear gain.
* The strongest published new-method paper on HBFMID, **LiteFracNet** (Chen, Wang & Lu 2026, *Applied Sciences* 16(15):7484; full text checked 2026-12-02), uses a different protocol: **training from scratch**, 300 epochs, SGD lr 0.01, batch 16, 640 px, the official 1,347/128/64 split. Over **5 paired seeds** it reports YOLO11 **90.03 ± 0.31** vs LiteFracNet **93.46 ± 0.34** mAP50 (paired t-test p < 0.001). Its single-module ablations range from +0.4 to +2.5 mAP50. No code is released.
* So in the **from-scratch regime**, architectural inductive biases matter more and run-to-run noise appears smaller (±0.3 mAP50). That is where an HBFMID new-method paper is realistically publishable — and it is also the community's comparison protocol.

## 2. Option C plan with gates

| Step | Runs (Kaggle) | Question | Gate |
|---|---|---|---|
| **C-G0 Scratch baseline** | B2-scratch (YOLO11n plain-head baseline, from scratch, 300 epochs), seeds 0, 1, 2 | Do we reproduce ≈ 0.90 mAP50 and a small seed spread like LiteFracNet's? | Pass if mean mAP50 is 0.88–0.92 and SD ≤ 0.01. Otherwise the protocol differs from the paper and we investigate first |
| **C1 Re-test MF-YOLO from scratch** | M1-scratch (MF-YOLO morphology-factorized head, from scratch), seeds 0, 1, 2 | Without pretrained features, does the label-structure prior help? | Go (MF-YOLO becomes the method paper) if M1-scratch beats B2-scratch by ≥ 1.5 mAP50 **and** ≥ 1.0 mAP50-95 on the 3-seed paired mean, with all 3 paired differences positive |
| **C2 New architecture module** (only if C1 fails) | Designed after C-G0, with a mechanism-level novelty matrix against LiteFracNet, FDEA-Net, Fracture-YOLO, FracDetNet | A module that encodes a fracture-specific prior our diagnostics revealed | Same gate as C1, plus a parameter-matched control |

**Odds (honest estimates):** C-G0 passes ≈ 70% (LiteFracNet used an older PyTorch and RTX 2080 Ti; Ultralytics versions differ). C1 succeeds ≈ 20–25% (it tied under pretraining, but priors matter more from scratch). C2 succeeds ≈ 30–40% within 3–4 weeks — architecture papers on HBFMID report +1 to +3.5 mAP50 from scratch, but our idea must also beat a capacity-matched control.

### C2 candidate ideas (to be checked in full before implementation)

| Candidate | Fracture-specific prior (from our evidence) | Closest published work (must differ from) | Early odds |
|---|---|---|---|
| **C2a Directional cortical-discontinuity module**: cheap oriented strip/depthwise filters in 4–8 directions compute "continuity along bone cortex"; the module highlights where continuity breaks (a fracture) and gates neck features | Fracture evidence is local (diagnostic D02: region corruption removes up to half of detections) and fractures are breaks in otherwise continuous cortical lines | FDEA-Net (rotation-aware encoding, 2026), Dynamic Snake Convolution (ICCV 2023), strip pooling (CVPR 2020) | Moderate |
| **C2b LiteFracNet extension** (your earlier plan): reconstruct its four modules and improve one (e.g. the OmniKernel neck) | Cross-scale interaction helps from scratch (+2.5 mAP50 for its neck) | LiteFracNet itself (no code; reconstruction risk) | Moderate, high engineering risk |
| **C2c Region–context dual-path neck**: separate local-evidence and anatomical-context paths fused by a learned gate | Diagnostics showed both fracture region and context matter for localisation | LiteFracNet OFPN, Fracture-YOLO critical-region attention | Low–moderate (overlap) |

## 3. Option A + B (robustness paper) — runs still needed

| Run | Full name | Seeds |
|---|---|---|
| ECR-B03 | Uniform clean-vs-corrupted consistency control | 1, 2 |
| ECR-M | ECR-Frac (region/context-conditioned consistency) | 1, 2 |
| ECR-B04 | YOLO11n + corruption augmentation + training-only degradation predictor (after Gu & Chen 2026) | 0, 1, 2 |

## 4. Run order (priority, ≈ 13 GPU-hours in total)

1. `B2_yolo11n_scratch` seed 0 and `M1_mf_yolo11n_scratch` seed 0 (≈ 1 h each) — first look at C1.
2. `ECR_B04_degradation_predictor` seed 0 (≈ 45 min).
3. `B2_yolo11n_scratch` and `M1_mf_yolo11n_scratch` seeds 1, 2.
4. `ECR_B03_uniform_consistency` and `ECR_M_ecr_frac` seeds 1, 2; `ECR_B04_degradation_predictor` seeds 1, 2.
