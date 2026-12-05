# 19 — HBFMID's measured weaknesses, a method aimed at them, and an evaluation that can prove gains

Date: 2026-12-05. Requirement (user): a method paper whose main result is an improvement on HBFMID in **both mAP50
and mAP50-95**, every component showing its own gain, then generalisation to another dataset — the structure of
LiteFracNet, our main competitor.

## 1. What LiteFracNet did (yes, the same structure)

* Main result on HBFMID's official split: YOLO11 90.03 ± 0.31 → LiteFracNet 93.46 ± 0.34 mAP50, 5 seeds, paired
  t-test. **mAP50-95 not reported.** Module ablation: single runs (+1.4, +0.5, +2.5, +0.4).
* Second dataset: GRAZPEDWRI-DX, **trained and tested there** (61.4 mAP50), not zero-shot.
* Its four modules strengthen the feature representation (context block, multi-scale detail block, cross-scale fusion
  neck, shared head). No code.

## 2. HBFMID's weaknesses, measured on our baseline (YOLO11n from scratch)

Per class, 5 identical runs, validation split (157 boxes):

| Class | Val boxes | AP50 mean ± SD | AP50-95 mean ± SD | Share of run-to-run noise in mAP50-95 |
|---|---|---|---|---|
| Transverse Displaced | 65 | **80.1** ± 3.6 | **31.1** ± 1.9 | 5 % |
| Oblique Displaced | 30 | 92.9 ± 3.3 | 44.2 ± 2.5 | 0 % |
| Comminuted | 15 | **79.9** ± 2.1 | 45.1 ± 2.7 | 2 % |
| Transverse | 14 | 98.2 ± 1.4 | 51.7 ± 4.7 | 0 % |
| Greenstick | 10 | **59.0** ± 2.0 | **22.2** ± 3.3 | 8 % |
| Healthy | 7 | 100 ± 0 | 72.2 ± 5.3 | 16 % |
| Oblique | 7 | 99.6 ± 0.8 | 60.3 ± 4.8 | 15 % |
| Spiral | 5 | 96.0 ± 5.6 | 45.0 ± 4.0 | 8 % |
| Segmental | 3 | 98.3 ± 3.8 | 77.1 ± 5.5 | 11 % |
| Linear | **1** | 100 ± 0 | 40.1 ± 9.9 | **34 %** |

Error types for each validation box (one baseline model, at its operating threshold):

| Outcome | Boxes | Where |
|---|---|---|
| Correct (IoU ≥ 0.5, right class) | 137 / 157 (87 %) | — |
| **Missed** | 15 (10 %) | Greenstick 4 of 10, Comminuted 4 of 15, Transverse Displaced 5 of 65; **small fractures (< 64 px) 8 of 39 (21 %) vs large 7 of 118 (6 %)** |
| …of which a correct box existed but with too low a score | 9 of 16 | under-confident on subtle fractures |
| Loose box (right place, IoU 0.1–0.5) | 4 | Transverse Displaced |
| Wrong subtype | **1** | displaced vs non-displaced accuracy 97–100 % |
| False alarms | 0.03 per image | — |

Median IoU of correct detections: Transverse Displaced 0.69, Greenstick 0.72, Spiral 0.72 (loose boxes → low
mAP50-95).

**Weaknesses (W):**
* **W1 Subtle and small fractures are missed or scored too low** (Greenstick, Comminuted, Transverse Displaced; small boxes).
* **W2 Boxes are loose**, especially for displaced and small fractures → mAP50-95 ≈ half of mAP50.
* **W3 Very little data**: the 1,347 training images are augmented versions of 449 source images (publisher);
  Greenstick has 81 training boxes, Linear 21, Segmental 18.
* **Not weaknesses**: subtype confusion, false alarms, X-ray vs MRI. (MF-YOLO targeted subtype structure, which is
  why it could not help.)

## 3. Why the official metric hides gains

* 5 of 10 classes have ≤ 7 validation boxes; they produce ≈ 84 % of the run-to-run variation of mAP50-95.
  **Linear has one validation box and alone causes a third of it.** A model can gain on the classes that matter
  (Transverse Displaced, Greenstick, Comminuted) and still lose overall because one Linear box moved.
* The official test split (64 images) has no Linear or Segmental box and one Greenstick box; the same baseline weights
  score between 81.9 and 93.8 mAP50 on it.
* Test-time augmentation (flip + scale), tested today on 4 saved baselines: validation mAP50 +0.6, +1.3, +1.0, −1.9;
  mAP50-95 −0.8, −1.5, −0.4, +0.1 → no consistent gain; dropped as a module.

## 4. Proposed method (working name: FracPrior-YOLO, Fracture-Prior YOLO)

Each module targets one measured weakness; each is a separate row in the ablation.

| Module | Targets | What it does | Why it should work |
|---|---|---|---|
| **M1 Fracture-prior pretraining** | W3, W1 | Before HBFMID, YOLO11n learns "fracture vs bone" on GRAZPEDWRI-DX's ≈ 18,000 radiologist-drawn fracture boxes (20,327 paediatric wrist X-rays); then trained on HBFMID as usual | HBFMID has 449 source images; COCO pretraining did not help (natural images). Greenstick, the worst class, is a paediatric fracture type that GRAZPEDWRI-DX contains in large numbers |
| **M2 Subtle-fracture scale path** | W1 (small, under-confident) | A high-resolution detection branch (stride 4) for small fractures, fed by the cross-scale features, active only where the coarse levels are unsure | Small fractures are missed 3.5× more often than large ones |
| **M3 Noise-aware box learning** | W2 | Box regression that learns how uncertain each edge is (distribution with learned spread) and down-weights inconsistent edges, so boxes converge to the consistent part of the labels | Our edge errors are 5–7 px and random (diagnostics), i.e. label variation; hard edge losses (FracEdge-YOLO) did not help |

Design details of M2 and M3 will be fixed after M1's result (M1 changes what the features already know).
Novelty check against LiteFracNet, FDEA-Net, Bone-MSCA, YOLO-P2 variants and box-uncertainty losses before building.

## 5. Evaluation plan that can show real gains

1. **Official split, LiteFracNet's protocol** (for direct comparison): 5 seeds, mean ± SD, paired t-test, mAP50 and
   mAP50-95, validation and test, per-class AP with box counts.
2. **Grouped 5-fold cross-validation on all 1,539 images** (folds keep every version of a source file together): every
   class is evaluated on ≈ 11× more boxes (1,771 vs 157; Linear 22 vs 1). Primary statistical evidence for each module.
   (Additional to the official split, not a replacement; precedent: an HBFMID paper with k-fold, H15.)
3. **Module rule** (fixed before running): a module is kept if its mean gain over the previous step is positive in
   both mAP50 and mAP50-95 on the cross-validation, positive in at least 4 of 5 folds, and does not lower the official
   split mean.
4. **Generalisation**: FracAtlas zero-shot (GRAZPEDWRI-DX is then used for M1, so it is not a test set).

## 6. Steps and cost

| Step | What | Kaggle cost |
|---|---|---|
| 1 | Download GRAZPEDWRI-DX labels + images; build a fracture-only training set; upload to Kaggle | — |
| 2 | M1 pretraining run (once) | ≈ 5–6 h |
| 3 | Baseline vs +M1 on the official split, 3 seeds each — first decision | ≈ 5 h |
| 4 | Grouped 5-fold CV of baseline and +M1 | ≈ 9 h |
| 5 | Build and screen M2, then M3 (same rule) | ≈ 10 h each |
| 6 | Final 5 seeds + CV + FracAtlas; manuscript | ≈ 10 h |

Risk: if M1 gives no gain, the fracture-knowledge route is closed and the paper relies on M2/M3; this is learned at
step 3 for about 10 GPU-hours.
