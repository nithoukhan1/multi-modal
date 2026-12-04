# S12 — FracEdge-YOLO (Fracture Edge-precise YOLO) version 2 and the control run (seed 0)

Date: 2026-12-04. Code commit `eca0be5`. YOLO11n from scratch, 300 epochs, official validation split.

## 1. Control run: is our training code costing accuracy?

`EDGE_none` = the FracEdge-YOLO code path with every module switched off (identical model to YOLO11n).

| Run | mAP50 | mAP50-95 | Last-20-epoch mAP50-95 | Recall | Held-out corruption |
|---|---|---|---|---|---|
| YOLO11n (standard code), seed 0 | 0.899 | 0.510 | 0.486 | 0.809 | 0.317 |
| Control (our code, all modules off), seed 0 | 0.904 | 0.500 | 0.482 | 0.838 | 0.334 |

* Our code does **not** cost accuracy systematically (last-20-epoch mean 0.482 vs 0.486).
* But two runs of the **same model with the same seed differ by 1.0 mAP50-95** at the best checkpoint
  (GPU non-determinism; Ultralytics also warns that `cache=ram` is not deterministic). The noise floor of a single
  comparison is therefore about ±1 point, even with paired seeds.
* **Rule fixed now, before seeing seed 1:** the YOLO11n reference for each seed is the mean of the standard run and the
  control run at that seed (seed 0: mAP50 0.902, mAP50-95 0.505).

## 2. Version 2 results (seed 0)

| Run | mAP50 | mAP50-95 | Δ vs reference (mAP50 / mAP50-95) | Last-20 mAP50-95 | Recall | Pooled fracture AP50-95 | Held-out corruption | Time |
|---|---|---|---|---|---|---|---|---|
| Reference (mean of the two YOLO11n runs) | 0.902 | 0.505 | — | 0.484 | 0.824 | 0.382 | 0.326 | 54 min |
| EDGE2_M34: M3 border refinement head + M4 high-precision box loss | **0.919** | **0.513** | **+1.7 / +0.8** | 0.473 | **0.903** | 0.379 | 0.339 | 69 min |
| EDGE2_full: M1 + M2 + M3 + M4 | 0.914 | 0.506 | +1.2 / +0.1 | 0.459 | 0.863 | 0.387 | **0.341** | 93 min |
| EDGE2_M4: high-precision box loss only | 0.900 | 0.482 | −0.2 / −2.3 | 0.469 | 0.859 | 0.382 | 0.304 | 52 min |
| (version 1) EDGE_M12: M1 wavelet downsampling + M2 detail injection | 0.904 | 0.499 | +0.2 / −0.6 | 0.468 | 0.842 | 0.386 | 0.328 | 75 min |

Version 1 → version 2 (same seed): full 0.487 → 0.506; M34 0.485 → 0.513. The loss fix worked.

## 3. Reading

1. **First positive signal of the whole new-method track:** M34 (border refinement head plus high-precision box loss)
   is above the reference on both metrics, with much higher recall (0.903 vs 0.824) and better robustness to unseen
   corruptions (0.339 vs 0.326).
2. **M4 alone hurts** (−2.3) at both versions. Inside M34 it is combined with M3; whether M4 helps or hurts M3 is
   tested by M3 alone (EDGE2_M3).
3. **M1 + M2 add nothing** so far (alone ≈ reference; full < M34).
4. Caution: the M34 gain (+0.8 mAP50-95) is below the ±1 noise floor, and its last-20-epoch mean (0.473) is below the
   reference (0.484). One seed cannot decide. The gate (two-seed mean ≥ +1.0 mAP50-95, mAP50 not lower by > 0.5)
   stands.

## 4. Next runs

| # | Config | Seed | Purpose |
|---|---|---|---|
| 1 | `EDGE2_M34_yolo11n_scratch` | 1 | Gate decision for the best variant |
| 2 | `EDGE2_full_yolo11n_scratch` | 1 | Gate decision for the full chain |
| 3 | `EDGE2_M3_yolo11n_scratch` | 0 | M3 border refinement head alone: does M4 help inside M34? |
| 4 | `EDGE_none_yolo11n_scratch` | 1 | Control at seed 1 (second half of the seed-1 reference) |
