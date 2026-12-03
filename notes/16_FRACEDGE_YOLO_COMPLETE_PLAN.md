# 16 — FracEdge-YOLO (Fracture Edge-precise YOLO): complete plan

Approved by the project owner on 2026-12-03 ("proceed"). Design rationale and measurements: `notes/15_FRACEDGE_YOLO_DESIGN.md`.
Every code is written with its full name. Base: Ultralytics 8.4.220 (pinned), YOLO11n, trained from scratch.

---

## Part 1 — The problem in one paragraph

On HBFMID, YOLO11n already finds fractures (AP 0.92 at 50% overlap), but its boxes are imprecise: each edge is off by
5–7 pixels, the errors are random, and small fractures are worst (median overlap 0.69). The finest detection grid of
YOLO11n is 8 pixels, so the model cannot place an edge more precisely than its features allow. Re-using the same
predictions (box voting) does not help. **The method must bring finer image detail to the box edges and train the
edges toward high overlap.**

## Part 2 — Framework

```
                 YOLO11n backbone                                      YOLO11n neck                       head
 X-ray 640×640
   │  L0 Conv s2 (P1, 320)
   │  L1 Conv s2 (P2, 160)
   │  L2 C3k2 ─────────────── P2 features (stride 4, 64 ch) ───────┬──────────────────────┐
   │  L3 Conv s2  + [M1 wavelet branch]  (P3, 80)                    │                      │
   │  L4 C3k2 ───────────────────────────────────────────┐          │                      │
   │  L5 Conv s2  + [M1 wavelet branch]  (P4, 40)          │          │                      │
   │  L6 C3k2 ─────────────────────────────┐              │          │                      │
   │  L7–L10 (P5, SPPF, C2PSA)              │              │          │                      │
   ▼                                        ▼              ▼          ▼                      │
                               top-down: L11–L16 ───► P3 neck (L16) ◄── [M2 detail injection]  │
                               bottom-up: L17 Conv s2 + [M1] ─► L19 (P4) ─► L20 Conv s2 + [M1] ─► L22 (P5)
                                                       │
                                     L23 Detect (P3, P4, P5) ─► coarse boxes + classes
                                                       │
                     [M3 Border Refinement Head] ◄─────┴──── edge feature map (stride 4) = fuse(P2, P3 neck)
                          reads features across each box edge, predicts a correction per edge
                                                       │
                                            final (refined) boxes
 Training: [M4 High-Precision Box Objective] on coarse and refined boxes + direct supervision of each edge correction
```

**One chain, one goal (edge precision):** M1 keeps edge detail when the image is shrunk → M2 brings 4-pixel detail to
the level that detects small fractures → M3 reads that detail exactly at the box edges and corrects them → M4 trains
the corrected edges toward high overlap.

**Safety rule learned from FracEvi-YOLO (Fracture Evidence-aware YOLO):** every module is **added** next to the
YOLO11n path and is **zero-initialised**. At the first training step the model's output is exactly YOLO11n's.

## Part 3 — Modules: what, how (implementation), inspiration, what is new

### M1 — Wavelet Detail-Preserving Downsampling

* **What it does:** a stride-2 convolution halves the image and loses fine detail (aliasing). A Haar wavelet transform
  halves the image *losslessly*: it splits it into one smooth band and three detail bands (horizontal, vertical,
  diagonal edges). M1 adds this lossless path next to the normal convolution.
* **Implementation:** at YOLO11n layers 3 and 5 (backbone, P2→P3 and P3→P4) and 17 and 20 (neck bottom-up path):
  `out = Conv_s2(x) + BN₀(Conv1×1(HaarDWT(x)))`. HaarDWT turns *c* channels at H×W into 4*c* channels at H/2×W/2
  (fixed, no parameters). `BN₀` = batch norm whose scale starts at 0, so the branch starts silent.
* **Inspiration:** HWD, Haar wavelet downsampling for semantic segmentation (Xu et al., *Pattern Recognition* 2023);
  SPD-Conv, space-to-depth convolution for small objects (Sunkara & Luo, ECML-PKDD 2022), used in LiteFracNet's neck;
  ADown downsampling in a 2026 fracture YOLOv8 (Frontiers in Medicine).
* **What is new:** added in parallel (not a replacement), on both backbone and neck, motivated by the measured
  sub-grid edge error.

### M2 — High-Resolution Detail Injection

* **What it does:** the P2 feature map (4-pixel resolution, layer 2) holds the finest detail, but YOLO11n never uses
  it for detection. M2 compresses it with the Haar transform to the 8-pixel grid (keeping its detail bands) and adds it
  to the P3 neck output (layer 16), which detects small fractures.
* **Implementation:** `P3_neck ← P3_neck + BN₀(Conv1×1(HaarDWT(P2)))` (64 → 256 → 64 channels). Layer 2 is added to the
  model's saved outputs.
* **Inspiration:** extra high-resolution (P2) levels for small objects (common in small-object YOLO variants; a P2
  head evaluated for fractures on FracAtlas by Xue et al., *Sci Rep* 2026); LiteFracNet's cross-scale neck.
* **What is new:** injection instead of a full extra P2 detection head (keeps the model nano-sized and the number of
  predictions unchanged); compared against a full P2 head in the experiments.

### M3 — Border Refinement Head

* **What it does:** for every predicted box it looks *across each of its four edges* in a fine (4-pixel) feature map
  and decides where the true edge is, within ±8 pixels, in 2-pixel steps.
* **Implementation:**
  1. Edge feature map `F = SiLU(BN(Conv1×1([P2, Upsample×2(P3_neck)])))`, 32 channels, stride 4.
  2. For one box and one edge: 5 points along the edge × 9 positions across it (−8, −6, …, +8 px) are sampled from `F`
     by bilinear interpolation (`grid_sample`). Max over the 5 along-edge points gives a profile of 9 positions × 32
     channels. Profiles of right and bottom edges are flipped so that every profile runs from inside to outside of the
     box; one shared small 1-D network then serves all four edges.
  3. 1-D network: `Conv1d(32→32, k=3) → SiLU → Conv1d(32→1, k=1)` → 9 scores → softmax → expected offset
     `Δ = Σ pₘ·oₘ`; the edge moves by Δ. The last layer starts at zero → uniform scores → Δ = 0 (no change at start).
  4. Training: applied to the boxes chosen by YOLO's task-aligned assigner (the positive predictions). Losses: the
     refined box against its annotation (CIoU, or Alpha-CIoU with M4) and an edge loss: the true offset (annotation edge
     − coarse edge, clipped to ±8 px) is spread over the two nearest of the 9 positions and trained with cross-entropy
     (the idea of YOLO's Distribution Focal Loss). Inference: applied to the 300 highest-scoring predictions per image
     before non-maximum suppression (cheap).
  5. Code: `src/fracedge/modules.py` (`BorderRefine`), `src/fracedge/model.py` (`FracEdgeModel`, `FracEdgeLoss`).
* **Inspiration:** BorderDet, border features for dense object detection (Qiu et al., ECCV 2020; +2.8 AP on COCO,
  largest gains at high overlap); Side-Aware Boundary Localization, SABL (Wang et al., ECCV 2020: each side located
  separately by bucketing); Cascade R-CNN (Cai & Vasconcelos, CVPR 2018: refine boxes in stages).
* **What is new:** edge-level refinement at stride 4 inside a one-stage YOLO11, with inside-to-outside profiles and a
  shared edge network; no fracture-detection paper found that refines box edges from border features.

### M4 — High-Precision Box Objective

* **What it does:** the normal box loss (CIoU) treats an overlap gain from 0.60 to 0.65 like one from 0.85 to 0.90.
  The power version (Alpha-IoU, α = 3) rewards the last pixels of overlap more. 
* **Implementation:**
  * Box loss on coarse boxes: `1 − IoU^α + (ρ²/c²)^α + (βv)^α` (Alpha-CIoU, α = 3, the paper's default; fixed, not tuned).
  * When M3 is on: the same Alpha-CIoU on the refined boxes (M3's own edge loss stays as in M3).
  * Code: `alpha_ciou` in `src/fracedge/modules.py`, `AlphaBboxLoss` in `src/fracedge/model.py`.
* **Inspiration:** Alpha-IoU (He et al., NeurIPS 2021); Generalized Focal Loss / Distribution Focal Loss (Li et al.,
  NeurIPS 2020); size-aware box losses for small fractures (ASC-YOLO, *Applied Sciences* 2025).
* **What is new:** the objective is applied to the refined edges, closing the chain M1 → M2 → M3 → M4.

### Size

Measured: YOLO11n 2.592 M; +M1 2.756 M; +M2 2.608 M; +M3 2.599 M; full 2.780 M (+7.3%). Training speed on the smoke test equals YOLO11n's. Reported with GFLOPs and speed (frames per second on the T4).

## Part 4 — Novelty and contributions (honest)

1. **Problem finding:** on HBFMID, lightweight detectors fail at box-edge precision (5–7 px random edge error, below
   the 8-px feature grid, worst for small fractures), not at finding fractures. Published HBFMID methods report only
   mAP50, which hides this.
2. **Method:** FracEdge-YOLO, the first fracture detector built as one chain around edge precision (lossless detail
   path, detail injection, stride-4 border refinement, high-precision objective), all zero-initialised.
3. **Evaluation:** paired 5-seed statistics, AP at every overlap level, edge error in pixels, small-fracture overlap,
   robustness to image corruptions, second dataset (FracAtlas).

Single parts are adapted from published work; this is normal for method papers in the target journals (LiteFracNet's
four modules are also adapted). Full-text checks of BorderDet, SABL, HWD, ASC-YOLO, FracDetNet and Fracture-YOLO are
done before writing the related-work section.

## Part 5 — Experiments

Protocol (unchanged, fixed before running): YOLO11n from scratch, 300 epochs, SGD lr 0.01, batch 16, 640 px, official
HBFMID split, validation for all decisions, test split used **once** at the end.

| Stage | What | Runs | Decision rule |
|---|---|---|---|
| E1 Build | code, unit tests (incl. half precision), GPU smoke runs, "starts equal to YOLO11n" check | local | all pass |
| E2 Screening, seed 0 | `EDGE_full` (M1+M2+M3+M4), `EDGE_M34` (refinement + objective), `EDGE_M12` (detail path), `EDGE_M4` (objective only) | 4 | early signal |
| E3 Screening, seed 1 | same 4 | 4 | **Gate:** full model ≥ +1.0 mAP50-95 (two-seed mean vs YOLO11n seeds 0–1) and mAP50 not lower by > 0.5 |
| E4 Ablation | M1, M2, M3 alone; leave-one-out (full minus each module) | 2 seeds each | contribution of each module |
| E5 Main claim | full vs YOLO11n, 5 paired seeds | +3 seeds each | paired t-test p < 0.05 on mAP50-95; 95% confidence interval |
| E6 Comparators | YOLOv8n, v10n, 11n, 12n, 26n (from scratch, done); YOLO11s; YOLO11n with a full P2 head; LiteFracNet (reported values); optional Bone-MSCA re-implementation | 3–6 | method table |
| E7 Generalisation | corruption robustness (seen and held-out corruptions); FracAtlas zero-shot and fine-tuned | per final model | second dataset |
| E8 Final | test split once; figures | — | — |

If the gate fails, the diagnostic logs (M3's learned corrections, edge errors) tell whether the remaining error is
annotation inconsistency (corrections near zero) or a design issue, before any further Kaggle time is spent.

## Part 6 — Evaluation metrics

* Standard: mAP50, **mAP50-95 (primary)**, precision, recall, per-class AP, fracture-only macro AP.
* Localisation (new for HBFMID): **AP75**, AP at each overlap level (0.50–0.95), median edge error in pixels,
  median overlap of found fractures, small vs large fractures.
* Stability: best-checkpoint and last-20-epoch mean; paired seed differences with 95% confidence intervals.
* Efficiency: parameters, GFLOPs, frames per second (T4).
* Robustness: mAP50-95 under seen and held-out corruptions; FracAtlas AP50.

## Part 7 — Visualisations (paper figures)

1. Framework diagram (Part 2, redrawn).
2. Motivation figure: AP at each overlap level for YOLO11n (the cliff at 0.75) and edge-error histogram.
3. AP-vs-overlap curves: YOLO11n vs FracEdge-YOLO (and each ablation).
4. Small vs large fracture overlap (bar chart).
5. Qualitative X-rays: annotation, coarse box, refined box, with arrows for each edge correction.
6. M3 edge profiles: the 9-position probability curves for sample edges.
7. M1/M2 detail maps: wavelet detail bands and the injected detail on sample X-rays.
8. Attention maps (EigenCAM) baseline vs ours.
9. Ablation bar chart with seed error bars.
10. Accuracy vs parameters / GFLOPs scatter (all YOLO families, LiteFracNet reported point).
11. Robustness curves over corruption strength.
12. FracAtlas examples (second dataset).
13. Training curves (mAP50-95 per epoch, mean ± seed spread).
14. Per-class AP table/heat map.

## Part 8 — Kaggle steps (same for every run)

1. Open the latest `notebooks/kaggle_train.ipynb` from GitHub (a fresh copy each time).
2. Settings: GPU T4 ×1, Internet ON, attach HBFMID and FracAtlas.
3. In cell 1 change only `CONFIG` and `SEED`.
4. Save Version → "Save & Run All (Commit)".
5. Upload the report zip (and the notebook) when it finishes.

E2 batch (seed 0): `configs/EDGE_full_yolo11n_scratch.yaml`, `configs/EDGE_M34_yolo11n_scratch.yaml`,
`configs/EDGE_M12_yolo11n_scratch.yaml`, `configs/EDGE_M4_yolo11n_scratch.yaml`. E3 batch: the same with `SEED = 1`.

## Part 9 — Timeline and odds

* Build and test: 1 day. E2 + E3: 2 days (8 runs ≈ 10 GPU-hours). E4–E6: 1 week. E7–E8 and figures: 1 week.
  Manuscript: 2–3 weeks.
* Odds: gate ≈ 40–45%; significant 5-seed gain ≈ 35–40%; publishable SCI JCR Q2/Q3 method paper ≈ 50%.
