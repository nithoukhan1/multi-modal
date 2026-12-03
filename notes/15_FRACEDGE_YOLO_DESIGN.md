# 15 — FracEdge-YOLO (Fracture Edge-precise YOLO): a new integrated multi-module method

Date: 2026-12-03. Status: **proposed, awaiting approval.** Name is provisional.
Supersedes the rethink options in `notes/14` and `experiments/S10` §4 (the project owner asked for one integrated
multi-module method, not single techniques).

---

## 1. Deep analysis: why FracEvi-YOLO (Fracture Evidence-aware YOLO) failed

| Evidence | What it means |
|---|---|
| YOLO11n already finds fractures: AP at IoU 0.50 = 0.92 | "Finding" is not the weak point |
| AP falls from 0.74 (IoU 0.70) to 0.46 (IoU 0.75), 0.28 (0.80), 0.00 (0.95) | Score is lost in **box precision** |
| Every FracEvi module (and MF-YOLO) raised recall but lowered mAP50-95 | FracEvi aimed at the wrong target (finding), and made boxes looser |
| Module A (strip kernels) *replaced* YOLO11n convolutions: −2.5 mAP50-95, 30% slower | New blocks must be **added** (starting as the exact baseline), never swapped in |
| Full FracEvi-YOLO −5.0 mAP50-95 | The modules did not form one chain; they competed |

## 2. New measurements on saved YOLO11n weights (no Kaggle cost)

Validation split, YOLO11n from scratch, seed 1. Scripts in the `scripts/diagnostics/` (ap_per_iou.py, iou_by_size.py, edge_error.py, box_voting.py).

| Measurement | Result | Meaning |
|---|---|---|
| Median IoU of a found fracture box with its annotation | **0.735** | Typical box is just below the 0.75 cliff |
| Median absolute error per box edge | **5–7 px** (≈ 7% of the box side) | Error is **smaller than the 8-px grid** (stride 8) of the finest detection level |
| Mean signed edge error | −2.2 / −0.5 / −0.6 / +1.4 px; width and height ratios 1.02 / 1.03 | **No systematic bias**: errors are random, not "boxes too big" |
| Smaller half of fracture boxes (side < ≈ 80 px) | median IoU **0.689**, only 24% ≥ 0.75 | **Small fractures** drive the loss |
| Larger half | median IoU 0.778, 63% ≥ 0.75 | |
| Box voting after detection (averaging overlapping boxes, whole-box or edge-wise using the box-distribution variance) | AP75 +2.0 to +4.5, AP85 −1.4 to −6.7, mAP50-95 −0.3 to −0.9 | Re-using the *same* information cannot fix the edges; the model needs **new, finer information** |

**Conclusion:** the bottleneck is sub-grid edge precision of small fracture boxes. The fix must bring finer
(stride-4) detail to the box edges and train the edges towards high overlap.

## 3. The method: four modules on one chain

```
X-ray → Backbone (+M1) → Neck (+M2) → Detect head → coarse box → (+M3) edge correction → final box
                                                    training objective (+M4) on the final box
```

| Module (full name) | Where | What it does (plain language) | Inspiration (literature) | What is new here |
|---|---|---|---|---|
| **M1 — Wavelet Detail-Preserving Downsampling** | Backbone stride-2 convs (layers 3, 5) and neck bottom-up convs (17, 20) | When the image is shrunk, a Haar wavelet branch keeps the fine edge information that normal stride-2 convolution throws away. Added in parallel to the original convolution, with a zero-initialised weight, so training starts as the exact YOLO11n | HWD Haar wavelet downsampling (Xu et al., *Pattern Recognition* 2023); SPD-Conv (2022; used in LiteFracNet's neck); ADown in fracture YOLOv8 (Frontiers 2026) | **Additive** (not replacing) wavelet path, on both backbone and neck bottom-up, motivated by the measured sub-grid edge error |
| **M2 — High-Resolution Detail Injection** | From backbone layer 2 (stride 4) into the P3 neck output (layer 16) | Sends 4-pixel-resolution detail (wavelet-compressed to the 8-pixel grid) into the level that detects small fractures, through a zero-initialised gate | P2 / high-resolution feature paths for small objects; LiteFracNet's cross-scale neck; Xue et al. 2026 (*Sci Rep*, P2 on FracAtlas) | Detail injected **only where small-fracture boxes are predicted**, without adding a full extra detection head (keeps it lightweight) |
| **M3 — Border Refinement Head** | After the Detect head | For every predicted box, reads the fine features **along each of its four edges** and predicts a small correction for each edge (±8 px, 2-px steps). Zero-initialised: starts as "no correction" | BorderDet (Qiu et al., ECCV 2020: border features; +2.8 AP on COCO, mostly at high IoU); Side-Aware Boundary Localization (Wang et al., ECCV 2020); cascade refinement (Cascade R-CNN 2018) | First **edge-level refinement at stride 4 inside a one-stage YOLO11** for fracture detection; no fracture paper found that refines box edges with border features |
| **M4 — High-Precision Box Objective** | Training loss | Trains the final (refined) box with a power-IoU loss that rewards the last few pixels of overlap more than a normal IoU loss does; also supervises M3's edge corrections directly | Alpha-IoU (He et al., NeurIPS 2021); Distribution Focal Loss (GFL, NeurIPS 2020); scale-aware losses for small fractures (ASC-YOLO, *Appl Sci* 2025) | Objective applied to the **refined** edges, closing the chain |

**How they work together (the integrating idea):** M1 keeps edge detail → M2 brings it to the small-fracture level
→ M3 uses it exactly at the box edges → M4 trains toward high overlap. Every module serves one measured quantity:
**edge position error**. (FracEvi's modules served different goals and pulled boxes apart.)

**Size:** expected +3 to +6% parameters over YOLO11n (2.59M), still a nano model.

## 4. Novelty statement (honest)

* Single components are adapted from published work (as in LiteFracNet, whose four modules are also adapted:
  ConvFormer, Mona, SPDConv + OmniKernel, shared head).
* Contributions:
  1. **Problem finding:** first measurement on HBFMID that its detectors fail at *box-edge precision* (sub-grid,
     random, small-fracture dominated), not at finding fractures; published HBFMID methods report mAP50 only.
  2. **Method:** first integrated, edge-precision-driven lightweight fracture detector (M1–M4 chain), including
     stride-4 border refinement inside YOLO11.
  3. **Evaluation standard:** paired 5-seed statistics, AP at each IoU, edge error in pixels, small-fracture IoU,
     corruption robustness, second dataset (FracAtlas).
* Still to verify in full text before writing: HWD and BorderDet uses in medical YOLO papers; ASC-YOLO, FracDetNet,
  Fracture-YOLO head designs.

## 5. Why it should succeed where FracEvi-YOLO failed

1. It targets the measured loss (IoU 0.75–0.95, 5–7 px edge error), not detection rate.
2. Every module is **additive and zero-initialised**: at the start of training the model *is* YOLO11n.
3. All modules serve one quantity, so they reinforce instead of compete.
4. The local test already shows that only new fine-detail information can help (voting did not), which is exactly what
   M1–M3 add.
5. Primary metrics are the honest ones: mAP50-95 and AP75; mAP50 must not drop.

## 6. Experiments and ablation plan

Protocol unchanged: YOLO11n from scratch, 300 epochs, SGD, 640 px, official split, test split once at the end.

| Stage | Runs | Purpose | Gate |
|---|---|---|---|
| E1 build | local | implement, unit tests (incl. half precision), smoke runs | tests pass; starts equal to YOLO11n |
| E2 screening, seed 0 (4 runs) | full (M1–M4); M3+M4; M1+M2; M4 only | early signal at lowest cost | — |
| E3 screening, seed 1 (same 4) | | two-seed decision | full: ≥ +1.0 mAP50-95 two-seed mean, mAP50 not lower by > 0.5 |
| E4 ablation completion | M1, M2, M3 alone; leave-one-out | per-module contribution table | — |
| E5 main claim | full vs YOLO11n, 5 paired seeds | paired t-test, 95% CI | p < 0.05 on mAP50-95 |
| E6 comparators | YOLOv8n/10n/11n/12n/26n (done), YOLO11s, LiteFracNet reported values; optional Bone-MSCA re-implementation | method table | — |
| E7 generalisation | corruption robustness; FracAtlas zero-shot and fine-tuned | second dataset | — |
| E8 final | test split once; visualisations: edge-correction arrows, AP-vs-IoU curves, small-fracture IoU, Grad-CAM-style maps | figures | — |

Kaggle cost: E2 + E3 = 8 runs × ~1.2 h ≈ 10 GPU-hours.

## 7. Odds (honest)

* Full model passes the two-seed gate (≥ +1.0 mAP50-95): **≈ 40–45%**.
* Significant 5-seed improvement in mAP50-95: **≈ 35–40%**.
* Publishable Q2/Q3 method paper overall: **≈ 50%** (the measured-bottleneck story, diagnostics and robustness add
  value even with a moderate gain).
* Main risk: if the 5–7 px edge error is mostly annotation inconsistency, no model can remove it; M3's learned
  corrections would stay near zero (we will see this in E2).
