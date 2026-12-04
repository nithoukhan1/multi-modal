# 17 — Why published HBFMID papers report "improved results" and our methods did not

Date: 2026-12-04. Sources: `literature/HBFMID_Literature.json` (15 publication records, as of 2026-11-27) and
all 60+ of our own Kaggle runs (`experiments/results/*/val_metrics.json`).

## 1. What the 15 published records actually are

| Group | Papers | Task and protocol | Comparable with our goal (new detector, official split)? |
|---|---|---|---|
| **Classification, not detection** | H06 (calibrated ROI classification, ground-truth crops, 70/15/15), H08 (ResNet/DenseNet + SVM etc., 99.4 % accuracy), H09 (EfficientNet-B4 + hybrid loss, 98 %), H10 (EfficientNet + RBF-SVM, also FracAtlas), H12 (22-class, MURA + FracAtlas + HBFMID + LERA), H13 (finger classification, no numbers) | Accuracy on image or crop labels | **No** — different task and metric (accuracy, not mAP) |
| **Benchmarks of existing YOLO models, no new method** | H01 (dataset paper, YOLOv8m 92.0 mAP50 / 48 mAP50-95, validation), H03 (YOLOv3-tiny…YOLOv10n, 90.2–92.3 / 48.3–51.1), H04 (YOLO11, abstract claims 99.5 mAP50) | Pretrained models, one run each | No new method. H04's 99.5 is ~7 points above every other official-split result and its split is not stated |
| **Changed data or split** | H02 (YOLOv9 hierarchical + extra X-rays, 93.5), H07 FDEA-Net (trained on another clinical dataset, tested on HBFMID X-rays: 97.5 / 66.4), H11 (DETR on HBFMID + MURA composite, 80.9), H14 (own 80/10/10 split, 97.0 / 59.8), H15 (improved YOLO11, k-fold, 97.2) | Extra data, own split or k-fold | **No** — numbers cannot be placed next to the official split. For H15, the publisher states the 1,347 training images are augmented versions of 449 originals; folds that are not grouped by original image (grouping not reported) put versions of the same X-ray on both sides |
| **New detection method on the official split** | **H05 LiteFracNet only** (Applied Sciences 2026) | From scratch, 300 epochs, 640 px, SGD, official 1,347 / 128 / 64; **5 seeds** for the main claim | **Yes — the only true comparator** |

**Finding 1.** Of 15 records, only one (LiteFracNet) did what we are trying to do. The others report higher numbers
because they solve a different task (classification), use a different split, add data, or just fine-tune existing
models without a new method.

## 2. LiteFracNet in detail

| Item | LiteFracNet | Ours |
|---|---|---|
| YOLO11n baseline, mAP50 | 90.03 ± 0.31 (5 runs) | 90.8 ± 0.7 (5 identical runs) — **baseline reproduced** |
| Method, mAP50 | 93.46 ± 0.34 (5 runs) | Our methods' multi-seed means: 90.3–91.6 |
| Metric reported | **mAP50 only** (no mAP50-95) | mAP50 and mAP50-95; our gate used mAP50-95 |
| Module ablation | **Single runs** (+0.4 to +2.5 mAP50 per module) | Two seeds per module |
| Run-to-run spread | SD 0.3 points | SD 0.7 (mAP50), 1.2 (mAP50-95) |
| Code | Not released | Public repository |
| Oddities | The same precision value (93.59 %) appears in several different tables | — |

**Finding 2.** LiteFracNet's baseline matches ours, so the protocols agree. Its reported method gain (+3.4 mAP50) is
larger than anything any of our ~45 full-data runs reached (highest single run 0.930). A +3.4 gain would be easy to
prove with 3 seeds in our setup, so it is either a genuinely stronger design (context and large-kernel modules) or a
result of details we cannot check (no code; its run spread is less than half of ours).

## 3. How single-run reporting creates "improvements" — shown with our own runs

Seed-0 runs from scratch, compared with the YOLO11n baseline at seed 0 (0.899 mAP50), exactly as most papers report:

| Our run (seed 0 only) | mAP50 | "Gain" if reported like a typical paper |
|---|---|---|
| FracEvi-YOLO B+D (Fracture Evidence-aware YOLO: evidence-guided gated fusion + fracture evidence head) | 0.923 | **+2.4** |
| FracEdge-YOLO M34 (border refinement head + high-precision box loss) | 0.919 | **+2.0** |
| MF-YOLO from scratch (morphology-factorized head) | 0.915 | **+1.6** |
| YOLOv10n from scratch (existing model) | 0.914 | +1.5 |
| FracEdge-YOLO full (all four modules) | 0.914 | +1.4 |
| **Control: identical YOLO11n, our code** | 0.904 | **+0.5 with no change at all** |

At seed 1 (baseline 0.918) none of them is ahead. **If we had stopped after one run, as most HBFMID papers do, we would
already have five "improved" methods** with gains of the size published in the literature. We did not stop, because a
second seed showed the gains were luck.

**Finding 3.** The difference between "them" and "us" is mainly the standard of evidence, not the ideas:
single run vs two seeds; mAP50 (less noisy, ignores box tightness) vs mAP50-95; no control vs an identical-model control.

## 4. What this means

1. Publishing a single lucky run would match most of the literature, but it would not survive a reviewer who asks for
   repeated runs (LiteFracNet set that bar on HBFMID), and it would not survive re-use by others. We do not recommend it.
2. The publishable standard on HBFMID is LiteFracNet's: 5 seeds, mean ± SD, paired t-test, mAP50 headline. With our
   mAP50 spread (0.7), that standard can prove a gain of about **+1.5 mAP50 or more**. None of our designs reached
   that on average (best from scratch: FracEvi-YOLO B+D +0.8; best pretrained: ECR-M, the region-consistency robustness
   method, +1.0 over 3 seeds), and gains in mAP50-95 need about +2–3 points.
3. Therefore a method paper needs a target where a method's effect is large compared with the evaluation noise.
   Cross-dataset generalisation (HBFMID → FracAtlas, 4,083 images, baseline AP50 ≈ 0.03–0.07) is such a target, and it
   has precedent: FDEA-Net (Mathematics 2026) was published on cross-dataset evaluation with HBFMID as the unseen set,
   and LiteFracNet itself claims "cross-dataset adaptability" on GRAZPEDWRI-DX.
