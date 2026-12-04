# 18 — Which external dataset, and how each component can show its own gain

Date: 2026-12-05. Requirement (user): the method must beat the baseline, and every added component must show its own
improvement in the ablation. Question: can another dataset replace FracAtlas for generalisation?

## 1. Why HBFMID alone cannot show per-component gains

Run-to-run spread of the unchanged YOLO11n on the 128-image validation split is 1.9 mAP50 / 2.9 mAP50-95
(S13, S14). A component worth +0.5 to +1.5 points cannot be separated from that spread with a feasible number of runs.

## 2. On an external test set, real effects repeat in every seed (measured today)

FracAtlas fracture AP50, three COCO-pretrained YOLO11n runs (seeds 0, 1, 2), each evaluated two ways:

| Seed | Normal inference | 3 × 3 tiled inference | Paired gain |
|---|---|---|---|
| 0 | 6.9 | 10.0 | +3.1 |
| 1 | 6.3 | 10.3 | +4.0 |
| 2 | 8.0 | 12.0 | +4.0 |
| Mean ± SD | 7.1 ± 0.9 | 10.8 ± 1.1 | **+3.7 ± 0.5** |

A change that addresses a real cause of the domain gap gives the same gain in every seed (paired SD 0.5), so a
component's contribution can be shown with 3 seeds. On HBFMID validation, paired differences between two runs of the
same model reach 2.9 points.

## 3. External datasets with fracture boxes

| Dataset | Images (fracture boxes) | Region / population | Labels and source | Fit as HBFMID's external test |
|---|---|---|---|---|
| **GRAZPEDWRI-DX** (Nagy et al., *Scientific Data* 2022) | 20,327 (≈ 18,090 fracture boxes), 6,091 patients | Paediatric wrist, close-up views | Boxes by paediatric radiologists; figshare, 16-bit PNG, 4 image zips of ≈ 4 GB + labels 30 MB | **Best.** Large, peer-reviewed, expert labels, close-up views like many HBFMID images (forearm/wrist), used by LiteFracNet (direct citation link). Baseline expected well above FracAtlas's 7 %, so gains are visible in absolute terms |
| **FracAtlas** (Abedeen et al., *Scientific Data* 2023) | 4,083 (717 fractured, 922 boxes) | Hand, leg, hip, shoulder; wide views, 91 % at 373 × 454 px | Boxes; figshare; already on Kaggle | Keep as the **hard** second external test (baseline 7 %) |
| Roboflow / Kaggle bone-fracture sets (e.g. 7-class elbow/fingers/forearm/humerus/shoulder/wrist set; RF100 "bone fracture") | 1,700–5,000 | Mixed upper limb | Crowd-sourced labels, unknown provenance and labelling rules | **Not recommended**: HBFMID itself came from Roboflow, so image overlap is possible; label quality unknown; reviewers trust them less |
| Mendeley "Human Bone Fractures" (r7jpwjd34n) | 1,539, 10 classes | — | Same counts and classes as HBFMID | **Cannot use**: appears to be a re-release of HBFMID itself |
| Zenodo "Bone Frac" (2024) | 3,715 | Elbow, wrist, humerus | Polygon labels (boxes derivable) | Possible later; provenance and licence to check |
| MURA, LERA, BFMRD | 40,000+ / 180 / 10,000+ | Upper limb / lower limb / multi-region | **Image-level labels only** (no boxes) | Optional extra: image-level fracture AUC from the detector's top score |

## 4. Recommendation

Primary external test: **GRAZPEDWRI-DX** (a fixed test subset of a few thousand images, patient-disjoint).
Second external test: **FracAtlas** (all fractured + normal images). Training stays on HBFMID only (same Kaggle cost per
run); HBFMID validation must not drop (non-inferiority).

Component rule (fixed before any run): a component is kept only if, over 3 paired seeds, its mean gain over the previous
step on the primary external test is positive in every seed and larger than twice the paired SD, the second external
test does not drop, and HBFMID validation does not drop by more than 1 mAP50.

## 5. Steps

1. Get GRAZPEDWRI-DX labels (30 MB) and one image part (≈ 4 GB, ≈ 5,000 images) locally; measure the HBFMID-trained
   baseline on it (no training), its seed spread, and which causes (scale, resolution, appearance, box style) matter.
2. Design the integrated method so each module targets one measured cause; novelty check against the domain-generalisation
   and fracture literature.
3. Build a reduced GRAZPEDWRI-DX test set (8-bit, resized) for a Kaggle dataset; add the external evaluation to the
   Kaggle notebook.
4. Incremental ablation: baseline → +module 1 → +module 2 → … , 3 seeds each, the rule in section 4.
5. Final: full method and baseline, 5 seeds, paired tests, HBFMID + both external tests; then the manuscript.
