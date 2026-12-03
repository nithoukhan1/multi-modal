# S9 — FracEvi-YOLO (Fracture Evidence-aware YOLO), Batch 1 (seed 0)

Date: 2026-12-03. Code commit for all five runs: `9ea5f86`. Protocol: YOLO11n from scratch, 300 epochs, SGD, 640 px,
official HBFMID validation split (128 images). Test split not touched.

## 1. Crash in two runs and its fix

* **What failed:** FE_full (all modules) and FE_C (Module C, box-quality head) crashed at Ultralytics' *final* validation,
  after all 300 epochs had trained. That step runs the fused model in half precision (fp16). The quality head received
  fp32 input while its weights were fp16 → `RuntimeError: Input type (float) and bias type (Half)`.
* **Second problem found while fixing:** in fp16 the evidence head (Module D) can overflow to NaN on an untrained or
  barely trained model. It did not affect the trained B+D run (its final validation finished and matched its training log).
* **Why my local tests missed it:** the local GPU (GTX 1660 Ti) fails Ultralytics' AMP check, so local training and
  validation run in fp32. Kaggle's T4 uses AMP.
* **Fix:** the quality head casts its input to its own dtype; the evidence head runs in fp32 at inference.
  New regression test `test_full_model_half_precision_inference` (fails before the fix, passes after); 69/69 tests pass.
* **No retraining needed for the screening numbers:** the per-epoch validation lines in the executed notebooks give the
  same numbers as the report files. This was checked on the three complete runs (best epoch FE_A 0.898/0.485 and
  FE_BD 0.925/0.492 from the log versus 0.897/0.484 and 0.925/0.492 from `results.csv`). Recovered values are stored in
  `experiments/results/FE_{full,C}_yolo11n_scratch_s0/val_from_log.json`. Robustness and FracAtlas numbers for these two
  runs are missing (they need the weights); they are not needed for the screening decision.

## 2. Results (validation, seed 0)

Baseline = YOLO11n from scratch (B2 scratch). Paired comparison uses the same seed (0); the three-seed mean shows the
seed-to-seed spread (mAP50 ± 0.009, mAP50-95 ± 0.014).

| Run | Modules | Params | mAP50 | mAP50-95 | Last-20-epoch mAP50 | Last-20-epoch mAP50-95 | Recall | Held-out corruption mAP50-95 | Train time |
|---|---|---|---|---|---|---|---|---|---|
| YOLO11n, seed 0 | — | 2.59M | 0.899 | 0.510 | 0.896 | 0.486 | 0.809 | 0.317 | 54 min |
| YOLO11n, 3 seeds | — | 2.59M | 0.908 ± 0.009 | 0.509 ± 0.014 | 0.909 | 0.482 | 0.820 | 0.319 | 53 min |
| FE_A | A strip kernels | 2.48M | 0.898 | 0.485 | 0.897 | 0.453 | 0.847 | 0.305 | 70 min |
| FE_D | D evidence head | 2.59M* | 0.892 | 0.497 | 0.912 | 0.471 | 0.851 | 0.306 | 57 min |
| FE_BD | B gated fusion + D | 2.74M | **0.925** | 0.492 | 0.905 | 0.459 | **0.888** | **0.328** | 64 min |
| FE_C | C box-quality head | 2.59M | 0.896 | 0.505 | 0.900 | 0.469 | 0.880 | — | — |
| FE_full | A + B + C + D | 2.63M | 0.900 | **0.460** | 0.880 | 0.430 | 0.863 | — | — |

\* evidence head is used only during training for FE_D.

## 3. Analysis

1. **The full integrated model is clearly worse** (mAP50-95 −5.0 points against the paired seed; more than three times
   the seed spread). The modules interfere rather than add up. FracEvi-YOLO as designed does not pass.
2. **Module A hurts.** It *replaced* YOLO11n's 3×3 bottleneck convolutions with depthwise strip kernels, so the
   backbone lost capacity (2.48M parameters), trained 30% slower and converged later (epoch 100: 0.367 vs 0.427 mAP50-95
   for the paired baseline). Design lesson: a new block should be *added* (zero-initialised, so training starts as the
   exact baseline), not swapped in.
3. **B + D is the only module with a positive signal.** It finds more fractures (mAP50 +2.6 points against the paired
   seed, +1.7 against the three-seed mean; recall 0.888 vs 0.809) and is the most robust run so far without corruption
   augmentation (held-out corruptions 0.328 vs 0.317). But boxes are less tight (mAP50-95 −1.8) and its last-20-epoch
   mAP50 (0.905) equals the baseline's (0.909), so the best-checkpoint gain may be partly checkpoint noise.
   **Seed 1 decides.**
4. **Modules C and D alone are neutral** (all differences within one seed spread).
5. **Where the mAP50-95 drop comes from:** mostly two classes with very few validation boxes, Linear
   (0.50 → 0.30–0.40) and Oblique (0.68 → 0.53–0.58). One or two boxes move these numbers, which is why the plan
   requires paired seeds before any decision.

## 4. Screening gate (fixed before running)

≥ +1.0 mAP50 (two-seed mean, against the paired baseline seeds) **and** mAP50-95 not lower.
After seed 0: no variant passes yet; FE_BD passes the mAP50 half and fails the mAP50-95 half.

## 5. Decision and next runs

* Dropped: FE_full, FE_A (as built), FE_AD, FE_ABD (all contain the harmful Module A).
* Batch 2 (seed 1): **FE_BD** (decides B + D), **FE_D** (paired control so the effect of B can be separated from D),
  **FE_C** (second seed for the quality head; now also gives robustness and FracAtlas numbers).
* In parallel (local, no Kaggle cost): redesign Module A as an *added*, zero-initialised direction branch that keeps
  the YOLO11n bottleneck, and prepare the B + C + D combination for when seed 1 is back.
* If FE_BD seed 1 also fails the mAP50-95 half, the evidence-guided idea is re-scoped
  (for example "evidence improves fracture recall and robustness"), and the method is reconsidered before more runs.
