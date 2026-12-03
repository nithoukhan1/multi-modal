# S11 — FracEdge-YOLO (Fracture Edge-precise YOLO), batch E2 (seed 0), and version 2

Date: 2026-12-03. Code commit `84e093d`. YOLO11n from scratch, 300 epochs, official validation split.

## 1. Results (seed 0, paired with YOLO11n seed 0)

| Run | Modules | mAP50 | mAP50-95 | Δ mAP50-95 | Last-20 mAP50-95 | Recall | Pooled fracture AP50 / AP50-95 | Held-out corruption | Time |
|---|---|---|---|---|---|---|---|---|---|
| YOLO11n | — | 0.899 | 0.510 | — | 0.486 | 0.809 | 0.832 / 0.375 | 0.317 | 54 min |
| EDGE_full | M1 + M2 + M3 + M4 | 0.900 | 0.487 | −2.3 | 0.462 | 0.819 | 0.851 / 0.366 | 0.297 | 93 min |
| EDGE_M34 | M3 Border Refinement Head + M4 High-Precision Box Objective | 0.882 | 0.485 | −2.5 | 0.459 | 0.803 | 0.830 / 0.374 | 0.305 | 69 min |
| EDGE_M12 | M1 Wavelet Detail-Preserving Downsampling + M2 High-Resolution Detail Injection | 0.904 | 0.499 | −1.1 | 0.468 | 0.842 | 0.854 / 0.386 | 0.328 | 75 min |
| EDGE_M4 | M4 only (Alpha-CIoU, α = 3) | 0.875 | 0.489 | −2.1 | 0.458 | 0.791 | 0.862 / 0.379 | 0.324 | 54 min |

No variant reaches the paired baseline in mAP50-95. EDGE_M12 is within one seed spread (± 1.4).

## 2. Why: the loss design, visible in the training logs

| Run | Final train box loss | Final train DFL loss | mAP50-95 at epoch 50 / 100 |
|---|---|---|---|
| YOLO11n | 1.03 | 1.50 | 0.189 / 0.427 |
| EDGE_full | **5.31** | **4.46** | 0.132 / 0.294 |
| EDGE_M34 | **5.24** | **4.41** | 0.163 / 0.344 |
| EDGE_M4 | **2.64** | 1.56 | 0.076 / 0.364 |
| EDGE_M12 | 0.99 | 1.45 | 0.094 / 0.364 |

1. **M3's losses were 3–5× larger than YOLO's own.** They were averaged over all positive predictions without YOLO's
   target-score weighting (YOLO's box loss is a score-weighted mean that focuses on well-aligned predictions) and were
   *added* on top of YOLO's terms, so localisation outweighed classification.
2. **M4 with a fixed α = 3 slows early training.** The gradient of IoU³ is 3·IoU², small while overlaps are low,
   so the model learns slowly at the start (epoch 50: 0.076 vs 0.189). Both runs with M4 started slowly.
3. M3's edge loss ended near its uniform value (≈ 1.95 vs ln 9 = 2.20): the edge corrections stayed small. Either the
   features did not get enough signal (point 1 drowned it) or part of the 5–7 px edge error is annotation noise.
   Version 2 separates the two.

Conclusion: batch E2 tested an imbalanced implementation, not a fair version of the method.

## 3. Version 2 (fixed before running; no validation tuning)

* **Balanced M3 losses:** weighted by the assigner's target scores and divided by their sum, exactly like YOLO's box
  and DFL terms; the box and DFL gains are shared half/half between coarse and refined terms, so the total weight of
  localisation equals YOLO's.
* **Progressive M4:** α rises linearly from 1 (ordinary CIoU) at the first epoch to 3 at the last.
* Check: in a 2-epoch GPU test, epoch-1 losses of version 2 equal those of the null control
  (box 3.35 vs 3.36; DFL 3.77 vs 4.24).
* Version 1 configs stay unchanged for reproducibility (`loss_norm` and `alpha_schedule` default to the version-1
  behaviour).

## 4. Null control

`EDGE_none` runs the FracEdge code path with every module switched off. It must reproduce YOLO11n from scratch
(0.510 at seed 0). Across all method families so far, most variants landed 0.5–2.5 points below the paired baseline;
the null control checks whether the custom training path itself costs accuracy, which would change how every earlier
comparison is read.

## 5. Next runs (seed 0)

1. `EDGE_none` (null control)
2. `EDGE2_full` (version 2, all modules)
3. `EDGE2_M34` (version 2, M3 + M4)
4. `EDGE2_M4` (version 2, M4 only)

EDGE_M12 is unaffected by the loss fix; its seed-1 run waits for these results.
