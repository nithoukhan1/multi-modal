# Architecture-family screening from scratch (new-method track, step C2)

**Date:** 2026-12-03 · Codes: `docs/GLOSSARY.md` · Raw data: `experiments/results/ARCH_*_scratch_s0/`

## 1. Integrity (4 runs PASS)
Commit `eac8865`, Tesla T4, seed 0, 300 epochs, `pretrained: false` (YOLOv8n, YOLOv10n, YOLO12n, YOLO26n YAMLs). Robustness and FracAtlas evaluations present.

## 2. Results (validation)

| Model, from scratch, 300 epochs | mAP50 | mAP50-95 | Fracture-class average mAP50-95 | Last-20-epoch mean mAP50-95 | Held-out-corruption mean mAP50-95 |
|---|---:|---:|---:|---:|---:|
| **YOLO11n plain-head baseline (B2-scratch), 3 seeds** | **0.908 ± 0.009** | **0.509 ± 0.014** | 0.482 ± 0.012 | 0.482 | 0.319 ± 0.017 |
| YOLOv8n, seed 0 | 0.910 | 0.503 | 0.475 | 0.481 | 0.348 |
| YOLOv10n (NMS-free), seed 0 | 0.914 | 0.505 | 0.483 | 0.489 | 0.362 |
| YOLO12n (area attention), seed 0 | 0.903 | 0.500 | 0.474 | 0.475 | 0.321 |
| YOLO26n (latest), seed 0 | 0.895 | 0.509 | 0.482 | 0.482 | 0.341 |

## 3. Verdict (rule fixed before the runs: a family must beat YOLO11n by ≥ 2 mAP50 points)
**No family passes.** All four lie within ±1.3 mAP50 points of YOLO11n — inside the YOLO11n seed spread (± 0.9). Very different designs (C2f, NMS-free heads, area attention, the newest YOLO26) give the same accuracy on HBFMID trained from scratch.

**What this means:**
1. On HBFMID, architecture changes of the size that separate YOLO generations do not move clean accuracy beyond run-to-run noise. This is a useful finding for the benchmark paper (option A).
2. LiteFracNet's reported +3.4 mAP50 (5 seeds, ± 0.3) is unusually large compared with this spread. Either its modules (especially its cross-scale neck, reported +2.5 alone) are exceptionally effective on HBFMID, or the gain depends on protocol details we cannot see (no code released).
3. For a new-method paper on HBFMID, the remaining evidence-based route is exactly that neck (C2b): **first test whether LiteFracNet's neck gain reproduces under our protocol**, then design an improved neck only if it does.

## 4. ECR-Frac robustness table — now complete
ECR-M seed 2 was evaluated locally from its weights: held-out-corruption mean mAP50-95 0.381. ECR-M (ECR-Frac) over 3 seeds: 0.384 ± 0.011, still below ECR-B01 corruption augmentation (0.414 ± 0.026). See `experiments/S7_SCRATCH_GATES_AND_ROBUSTNESS_REPORT.md` §4.
