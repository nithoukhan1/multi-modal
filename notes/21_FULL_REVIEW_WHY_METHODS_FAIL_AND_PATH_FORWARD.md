# 21 — Full review: every method we tried, the comparison articles, why our methods fail, and the path to a defensible method paper

Date: 2026-12-08. Requested by the user (project owner): "I want all the details of our novel ideas … why our methods
fail? what we are missing or doing mistakes? … crawl in the literature and also do deep analysis then respond."

All HBFMID numbers are percent, best checkpoint on the official 128-image validation split (157 boxes), written as
**mAP50 / mAP50-95**. "Seed" = one repeat of the same training run. Full names are written next to every short code;
the full list is in `docs/GLOSSARY.md`.

---

## Part 0 — The short answer (read this first)

1. **Our methods are not failing because the ideas are worse than the published ones.** They fail because on HBFMID's
   official validation split *every* model, ours and existing ones, lands on the same plateau: about **90–92 mAP50 and
   49–52 mAP50-95**. Over 80 runs, 6 method families, 5 YOLO generations and 2 training regimes, the highest single run
   ever was 93.0 mAP50 and 52.3 mAP50-95. Architecture does not move this dataset (Part 3, finding F1).
2. **The validation set is too small to see gains below about 1.8 mAP50 / 2.9 mAP50-95 even with 5 seeds** (Part 3,
   F2). Published papers avoid this problem by reporting single runs, choosing the best of many alternatives, and
   reporting mAP50 only. Done that way, we would already have "improved" methods: our best seed-0 run was +2.4 mAP50
   over the seed-0 baseline (Part 4).
3. **We also made real design mistakes** (Part 5): ideas were chosen before measuring where the baseline loses points;
   we spread effort over many ideas instead of improving one; we kept the from-scratch recipe even for changes that
   need their own schedule; we made module decisions on 128 images instead of cross-validation; we never re-implemented
   LiteFracNet; and **we dropped ECR-Frac (evidence-conditioned region/context consistency), the only method that was
   above the baseline in both metrics over 3 seeds (+1.0 / +0.8)**, because it failed a robustness target, not because
   it failed on clean accuracy.
4. **Recommended path (Part 6):** two cheap, decisive experiments first (about 15 GPU-hours):
   (a) confirm ECR-Frac's clean gain with 5 paired seeds; (b) re-implement LiteFracNet under our protocol so the SOTA
   comparison is fair. Then build one integrated method on what survives, with module decisions made on grouped 5-fold
   cross-validation, and fracture-prior pretraining as the generalisation component (FracAtlas ×2–3, every seed).
5. **Honest odds:** beating our YOLO11n baseline in both metrics with 5 seeds is realistic (about 40–60 %, if ECR-Frac
   confirms or LiteFracNet's neck reproduces). Beating LiteFracNet's *reported* 93.46 mAP50 on the validation split is
   unlikely (under 15 %): it is above every run we have ever produced. Beating a *re-implemented* LiteFracNet under
   identical settings is the defensible way to claim "outperforms the state of the art", and it is what reviewers accept.

---

## Part 1 — Every method we tried: idea, implementation, result against the baseline

**Baselines.** From-scratch protocol (LiteFracNet's: no pretrained weights, 300 epochs, SGD, lr 0.01, 640 px, batch 16):
YOLO11n, 5 identical runs **90.8 ± 0.7 / 50.4 ± 1.2** (range 89.9–91.8 / 49.4–52.3).
COCO-pretrained protocol (base-article style, 200 epochs): YOLO11n, 3 runs **91.3 / 50.7**.
FracAtlas (zero-shot, never trained on) fracture AP50: from-scratch baseline 3.3, pretrained baseline 7.1.

### 1.1 MF-YOLO (morphology-factorized head), 2026-11-28 to 2026-12-02

| | |
|---|---|
| Problem targeted | HBFMID's 10 classes are combinations (fracture pattern × displaced or not), but YOLO treats them as 10 unrelated labels; rare classes are weak |
| Idea | Each class score = fracture score × group score (simple / multifragmentary / incomplete) × pattern score × displacement score; logit adjustment for rare classes (Menon et al., ICLR 2021); auxiliary losses on each factor |
| Implementation | Custom detection head and loss in `src/mf_yolo/`; controls R1 (random-grouping control), H1 (plain head + auxiliary group classifier), W1 (WordTree-style hierarchy control); ablations A4 (no logit adjustment), A5 (no auxiliary losses) |
| Result, pretrained, 3 seeds | 91.2 / 50.4 → **−0.1 / −0.3** |
| Result, from scratch, 3 seeds | 91.3 / 48.5 → **+0.5 / −1.9** (recall +4.9) |
| Result, 25 % and 50 % of the training data | no difference (within ±1 mAP50-95) |
| Why it failed (measured later) | Subtype confusion is not a weakness of the baseline: only **1 of 157** validation boxes gets the wrong subtype; displaced vs non-displaced is 97–100 % correct. The head solved a problem the data does not have |

### 1.2 ECR-Frac (evidence-conditioned region/context consistency), 2026-11-30 to 2026-12-02

| | |
|---|---|
| Problem targeted | Fracture detectors collapse on degraded images (mild noise: localisation recall 85 % → 31 %) |
| Idea | Teacher–student consistency training: the fracture region and the surrounding context are corrupted separately, and localisation and subtype consistency are weighted by how reliable the evidence is |
| Implementation | `src/ecr_frac/`; controls ECR-B01 (corruption augmentation), ECR-B03 (uniform clean-vs-corrupted consistency), ECR-B04 (degradation-parameter predictor, after Gu & Chen 2026); COCO-pretrained, 200 epochs |
| Result on clean HBFMID, 3 seeds | **ECR-M (full ECR-Frac) 92.3 / 51.5 → +1.0 / +0.8**; same-seed differences mAP50 +2.0, +1.2, −0.2; mAP50-95 +0.1, +0.6, +1.6 (paired p = 0.26 and 0.22, not yet significant). Controls: ECR-B01 −0.1 / +0.4, ECR-B03 −0.9 / 0.0, ECR-B04 +0.7 / +0.6 |
| Result on its own target (held-out corruptions) | 38.4 mAP50-95 vs 41.4 for plain corruption augmentation → **failed its pre-registered robustness rule** |
| FracAtlas | 4.9 vs 7.1 (lower) |
| Verdict then | Stopped (robustness target missed) |
| **Re-reading now** | **It is the only method of about 25 variants with a positive mean in both clean metrics over 3 seeds**, and its region-conditioned consistency beats uniform consistency by +1.9 / +0.8, so the component shows its own effect. It was judged against a different goal (robustness) from the one we have now (clean HBFMID accuracy) |

### 1.3 Existing architectures from scratch (screening), 2026-12-03

YOLOv8n 91.0 / 50.3 · YOLOv10n 91.4 / 50.5 · YOLO12n 90.3 / 50.0 · YOLO26n 89.5 / 50.9 (one seed each). All within
±1.3 mAP50 of YOLO11n. **Very different designs (C2f blocks, NMS-free heads, area attention, the newest YOLO26) give the
same accuracy on HBFMID.**

### 1.4 FracEvi-YOLO (Fracture Evidence-aware YOLO), 2026-12-03

| Module (full name) | What it does | Runs | Result | Δ vs baseline |
|---|---|---|---|---|
| A, orientation-selective strip-kernel block | Long thin convolutions (k = 11) along fracture-line directions, replacing YOLO11n bottlenecks | 1 | 89.8 / 48.5 | −1.0 / −2.0 |
| D, fracture-evidence head | Training-only heatmap of where the fracture line is | 2 | 89.8 / 49.5 | −1.0 / −0.9 |
| B + D, evidence-guided gated fusion + evidence head | The evidence map gates neck features | 2 | 91.6 / 50.4 | **+0.8 / −0.1** |
| C, distribution-guided box-quality head | Box-quality score from the edge-distribution sharpness | 2 | 88.9 / 50.8 | −1.9 / +0.4 |
| Full (A + B + C + D) | All four | 1 | 90.0 / 46.0 | −0.8 / −4.4 |

Why it failed: the evidence modules raise recall but loosen boxes (mAP50-95 drops); module A removes capacity from the
backbone and slows training by 30 %; four extra losses compete with YOLO's own box loss.

### 1.5 FracEdge-YOLO (Fracture Edge-precise YOLO), 2026-12-03 to 2026-12-04

| Module (full name) | What it does |
|---|---|
| M1, wavelet detail-preserving downsampling | Haar-wavelet downsampling instead of strided convolution |
| M2, high-resolution detail injection | Stride-4 detail added into the stride-8 features |
| M3, border refinement head | Re-scores each box edge from features sampled along the edge (±8 px) |
| M4, high-precision box objective | Alpha-CIoU (α = 3); version 2 ramps α from 1 to 3 |

Results: version 1 (unbalanced losses) −0.4 to −3.3 mAP50; version 2 full 90.8 / 50.1 (+0.0 / −0.3, 2 seeds); version 2
M3 + M4 90.2 / 51.0 (−0.5 / +0.6, 2 seeds). Stopped at the two-seed gate.
Why it failed: box edges are limited by the annotations themselves. The baseline's boxes agree with the labels only up to
IoU ≈ 0.7 (AP drops from 74 at IoU 0.70 to 46 at IoU 0.75), and annotated edges vary by 5–7 px. A sharper box loss fits
noisy edges harder; it cannot recover precision that the labels do not contain.

### 1.6 FracPrior-YOLO (Fracture-Prior YOLO), 2026-12-05 to 2026-12-08

| Module (full name) | Implementation | Runs | Result | Δ vs baseline | FracAtlas AP50 |
|---|---|---|---|---|---|
| M1, fracture-prior pretraining (full transfer) | YOLO11n pretrained on GRAZPEDWRI-DX fracture boxes (19,352 images, 17,164 boxes, patient split), then the HBFMID recipe | 3 | 91.3 / 49.0 | +0.5 / −1.4 | **9.3** |
| M1b, fracture-prior pretraining with a fresh box branch | As M1, box branch of the head re-initialised | 3 | 89.7 / 48.7 | −1.1 / −1.7 | 8.7 |
| M1c, fracture-prior pretraining with box-style harmonisation | GRAZPEDWRI-DX boxes enlarged ×1.33 / ×1.19 to HBFMID's style before pretraining | 3 | 91.0 / 49.1 | +0.2 / −1.4 | 7.0 |
| M2, subtle-fracture scale path | Extra stride-4 detection level (`configs/models/yolo11n-p2.yaml`) | 3 | 89.7 / 49.5 | −1.0 / −0.9 | 3.8 |
| M3, noise-aware box learning | Gaussian edge-distribution targets instead of the two-bin DFL target (`src/mf_yolo/noise_box.py`) | 3 | 89.6 / 49.7 | −1.1 / −0.7 | 4.1 |

Why: pretrained starts converge 3× faster, then over-fit box precision under a 300-epoch, lr-0.01 recipe that was built
for training from scratch. M2 adds no pixels because HBFMID images are 640 × 640 at source. M3 changes a loss that is
already a distribution (DFL), so the effect is small. Full analysis in `experiments/S15`–`S17`.

### 1.7 Smaller checks

* Test-time augmentation (flip + scale), 4 baselines: mAP50 +0.6, +1.3, +1.0, −1.9 → no consistent gain.
* Tiled 3 × 3 inference on FracAtlas: +3.7 ± 0.5 AP50 in every seed (a generalisation effect, not an HBFMID method).
* FEH-YOLO (training-only fracture-evidence heatmap) and MF-YOLO v2 (recall-preserving factorized head): built and
  tested in code, never run (paused when FracEvi-YOLO started).

Figure with every run against the baseline noise band: `experiments/figures/all_runs_vs_noise.png`.

---

## Part 2 — The comparison articles and what they actually report

### 2.1 On HBFMID

| Paper | Method | Protocol | Runs | Reported | Comparable with our main result? |
|---|---|---|---|---|---|
| **Parvin & Rahman 2024, Applied Intelligence (base article)** | YOLOv8m, no change | COCO-pretrained, AdamW, 50/100/200 epochs, official split | 1 | 92 / 48 (200 epochs), 90 / 49 (100), validation | Yes (pretrained regime). No new method |
| ASES 2025 congress | YOLOv3-tiny, v5n, v9t, v10n | pretrained, official split | 1 each | 92.3 / 48.3; 90.2 / 49.2; 91.3 / 51.1; 90.4 / 50.1 | Yes; benchmark only |
| **LiteFracNet, Chen, Wang & Lu 2026, Applied Sciences (main competitor)** | YOLO11n + C3-CFormer (context block) + C2Mona (multi-scale detail block) + OFPN (OmniKernel fusion pyramid neck) + FED-Head (shared head) | from scratch, 300 epochs, SGD, seed 0, official split; RTX 2080 Ti | ablation 1 run; final 5 runs | **YOLO11 90.03 ± 0.31 → 93.46 ± 0.34 mAP50** (paired t-test p < 0.001); single run 93.53; **no mAP50-95** | Yes, same protocol as ours. Details in 2.2 |
| FDEA-Net 2026, Mathematics | New modules | trained on another clinical dataset, tested on HBFMID X-rays | 1 | 97.5 / 66.4 | No (different training data, X-ray subset) |
| YOLOv11 comparison 2025 (CNAHPC) | YOLO11 | split not stated | 1 | 99.5 mAP50 | No (≈7 points above every official-split result; split unknown) |
| Improved YOLOv11 + k-fold 2025 (RAAICON) | YOLO11 changes | k-fold, own split | — | 97.2 mAP50 | No (different evaluation) |
| Agentic multimodal 2026 symposium | YOLOv8n fusion | own split | — | 97.0 / 59.8 | No |
| Hierarchical YOLOv9 + Grad-CAM++ 2025 | YOLOv9 | adds extra X-rays | — | 93.5 | No (more data) |
| DETR long-bone 2026 | DETR | HBFMID + MURA composite | — | 80.9 | No |
| Six classification papers 2026 | EfficientNet, ViT, SVM … | image or crop classification | — | 96–99 % accuracy | No (different task) |

### 2.2 LiteFracNet, read in full today (www.mdpi.com/2076-3417/16/15/7484)

What it does well: the same protocol as ours, 5 paired seeds for the final claim, a second dataset.
What a reviewer would question, and why it matters for us:

1. **Module choice by single runs among many alternatives.** Tables 2–6 compare about 24 alternative blocks (8 for the
   context block, 4 for the detail block, 3 necks, 3 heads, 5 backbones), one run each, and keep the best in every slot.
   The ablation (Table 7) is also single runs: +1.4, +0.5, +2.5, +0.4 mAP50.
2. **Its other baselines are far weaker than ours under the same stated protocol**: YOLOv10n 83.7 (ours 91.4),
   YOLO12n 85.8 (ours 90.3), YOLOv9t 85.5. Its YOLO11n (89.9) matches ours (90.8). So the comparison table is not a
   reliable picture of what existing detectors reach on HBFMID.
3. **Which split the tables report is not stated.** Section 3.1 says the selected model "was subsequently evaluated on the
   independent test set", but no table says validation or test. Our validation and their (possibly test) numbers may not
   be the same quantity. On the 64-image test split, the same baseline weights score anywhere from 81.9 to 93.8 mAP50.
4. mAP50 only, no mAP50-95. Seed spread 0.31 (ours 0.75). No code; Data Availability says "Data sharing is not
   applicable". Internal inconsistencies: 93.53 (single) vs 93.46 (5-run mean); 89.88 vs 90.03 for YOLO11.
5. Second dataset: GRAZPEDWRI-DX **trained and tested there** (16,233 / 4,094), YOLO11 59.98 → 61.39 mAP50 (+1.4). The
   authors themselves describe this as "partial cross-domain adaptability".

Conclusion: LiteFracNet's 93.46 is above every one of our 80+ runs (best 93.0). Either its design is unusually effective
on HBFMID, or the number depends on details we cannot check. **The only way to know is to re-implement it under our
protocol** (Part 6, Stage 1a).

### 2.3 Fracture-detection method papers on other datasets (how gains are reported)

| Paper | Dataset | Reported gain | Evidence |
|---|---|---|---|
| ResYOLO11 (ResNet backbone in YOLO11), Scientific Reports 2026 | FracAtlas, GRAZPEDWRI-DX | 96.8 → 97.0 (n), 98.1 → 98.6 (x) mAP50 | Gains of 0.2–0.5, made convincing by repeating across all 5 model sizes |
| FracDetNet, arXiv 2025 | GRAZPEDWRI-DX | about +4 mAP50 | single runs, own split |
| Fracture-YOLO (scale-aware head), arXiv 2025 | GRAZPEDWRI-DX | 65.2 / 40.0, about +4 mAP50 | single runs |
| ASC-YOLO, Applied Sciences 2025 | GRAZPEDWRI-DX | +7.4 mAP50 vs YOLOv8 | single runs |
| WCAY, Scientific Reports 2024 | FracAtlas, GRAZPEDWRI-DX | 64.4 mAP50 | single-run module ablation |
| BF-YOLOv11n (Focal-SIoU), Sensors 2025 | multi-site X-ray | small gains | single runs |

Pattern: 3–4 modules, each justified by a fracture-specific story, a single-run ablation table, mAP50 as the headline,
a larger dataset (GRAZPEDWRI-DX's 20,000 images give much smaller noise than HBFMID's 128-image validation split).

---

## Part 3 — Deep root-cause analysis: why our methods fail while the baseline does well

### F1. HBFMID has a plateau that no architecture crosses

| Evidence | Numbers |
|---|---|
| 5 YOLO generations from scratch | 89.5–91.4 mAP50, 50.0–50.9 mAP50-95 |
| YOLO11s (4× larger) and YOLOv8n, pretrained | 91.1 / 50.8; 92.0 / 50.1 |
| About 25 method variants, 6 families | means 87.5–92.3 mAP50, 46.0–51.5 mAP50-95 |
| Best single run ever | 93.0 / 52.3 |

Cause: the training set is **449 source images** (each appears 3 times as augmented versions); the baseline already finds
87 % of validation boxes correctly. The remaining errors are concentrated: 15 missed boxes (Greenstick 4 of 10, Comminuted
4 of 15, Transverse Displaced 5 of 65; small fractures missed 21 % vs 6 % for large) and loose boxes. Capacity and
architecture are not the bottleneck; **data and label precision are**.

### F2. The validation split cannot see small gains (statistical power)

Measured run-to-run SD of the unchanged YOLO11n: 0.75 mAP50, 1.24 mAP50-95. The smallest true gain that a paired
comparison detects 80 % of the time (α = 0.05):

| Seeds per model | mAP50 | mAP50-95 |
|---|---|---|
| 3 | 3.3 | 5.4 |
| 5 (LiteFracNet's design) | **1.8** | **2.9** |
| 10 | 1.1 | 1.7 |

LiteFracNet's own modules (+0.4 to +2.5) are mostly below this line; they were shown with single runs, which cannot
separate them from noise. **Asking that every component show its own gain on the official split** is only possible for
components worth about 2 mAP50 / 3 mAP50-95. Why: 5 of 10 classes have ≤ 7 validation boxes; Linear has one box, which
alone causes about a third of the mAP50-95 variation. A model can improve the classes that matter and still lose because
one Linear box moved.

### F3. mAP50-95 has a ceiling set by the labels

AP falls from 74 at IoU 0.70 to 46 at IoU 0.75 and 18 at 0.85: predicted boxes agree with the annotation only to about
IoU 0.7, and annotated edges disagree by 5–7 px at random. Every method that increases recall (MF-YOLO, FracEvi-YOLO
evidence modules, fracture-prior pretraining) produces a few more loose boxes and loses mAP50-95. Requiring both metrics
is roughly twice the hurdle of the field's mAP50-only standard.

### F4. Our results say most of our ideas truly do not help (not just noise)

If a module had a true gain of +1.0 in both metrics, the "positive mean in both, 3 seeds" rule would pass it 80 % of the
time; a useless module passes 25 % of the time. Of about 25 variants, only ECR-Frac (evidence-conditioned
region/context consistency) passed. So the honest reading is: **the effects of our modules are near zero or negative,
except ECR-Frac**, and that one was never followed up for clean accuracy.

### F5. Published gains look larger mainly because of how they are measured

* Winner's curse: choosing the best of k single-run alternatives that are all truly useless gives an expected "gain" of
  +1.2 (k = 5), +1.6 (k = 10), **+2.1 mAP50 (k = 24, LiteFracNet's number of alternatives)** under our noise.
* Our own seed-0 runs reported the usual way: FracEvi-YOLO B + D (evidence-guided gated fusion + evidence head) +2.4,
  FracEdge-YOLO M3 + M4 (border refinement head + high-precision box loss) +2.0, MF-YOLO from scratch +1.6, YOLOv10n
  +1.5, and **the identical-model control +0.5**. At seed 1 none of them was ahead.
* Weak baselines (LiteFracNet's YOLOv10n 83.7 vs our 91.4), different splits, extra data, or classification accuracy
  instead of detection mAP make other numbers look higher.
* The methodology literature finds the same: top Kaggle medical-imaging entries are within run-to-run variability
  (Varoquaux & Cheplygina, npj Digital Medicine 2022); retraining variance makes 15 % of "significant" comparisons false
  (Bosma et al., PMLR 2024); differences around 1 % are likely false claims whatever the test-set size (arXiv 2511.02453,
  2025); data sampling, initialisation and hyperparameter variance change benchmark conclusions (Bouthillier et al.,
  MLSys 2021); fair re-evaluation erased a decade of claimed gains in metric learning (Musgrave et al., ECCV 2020).

---

## Part 4 — How the literature achieves and justifies gains (summary of the crawl)

1. **Module stacking with a fracture story.** 3–4 modules in backbone, neck and head (context, multi-scale detail,
   cross-scale fusion, lighter head), each motivated by "fractures are thin, low-contrast, multi-scale".
2. **Selection by single runs.** Alternatives compared once; the best kept; ablation once (LiteFracNet, FracDetNet,
   Fracture-YOLO, ASC-YOLO, WCAY).
3. **mAP50 headline.** mAP50-95 rarely reported, or only as a secondary column.
4. **Final confirmation on a few seeds** (LiteFracNet: 5 seeds, paired t-test) — the strongest standard on HBFMID.
5. **Larger datasets** (GRAZPEDWRI-DX, 20,327 images) where noise is small, so +1–4 points are visible.
6. **Consistency across model sizes** instead of seeds (ResYOLO11: +0.2–0.5 at every size, accepted in Scientific
   Reports).
7. **Knowledge-transfer methods give the largest robust gains on small data**: localisation distillation (Zheng et al.,
   CVPR 2022: about +2 AP on COCO with no inference cost); task-related pretraining (crack-image pretraining helps
   fracture YOLO on a small dataset, IEEE); frequency-guided distillation for fracture detection (FGBVD-KD).
   This matches our only robust effect (fracture-prior pretraining → FracAtlas ×2–3).

---

## Part 5 — What we did wrong or missed (honest list)

| # | Mistake or gap | Effect | What to do instead |
|---|---|---|---|
| E1 | **Ideas chosen before measuring the error budget.** The analysis of where the baseline loses points (`notes/19`) came after four families | MF-YOLO fixed subtype confusion (1 box of 157); FracEdge-YOLO fixed box edges that the labels cannot support | Start every idea from the error budget: how many boxes can it fix, and is that ≥ the detectable gain (F2)? |
| E2 | **No power analysis before choosing the target** | Modules worth +0.5 to +1 could never be shown | Fix the minimum detectable gain first; only pursue ideas that can plausibly reach it |
| E3 | **Breadth over depth**: 6 families, about 25 variants, 1–3 seeds each, each family stopped after 2 seeds | No idea got a design iteration | One core idea, improved in 2–3 rounds using cross-validation |
| E4 | **One recipe for every change.** The from-scratch schedule (300 epochs, lr 0.01) was kept even for a pretrained start | M1 converged 3× faster, then over-fit box precision; its mAP50-95 loss is partly a recipe artefact | Each component gets the standard schedule for its kind (for example a fine-tuning schedule for a pretrained start), fixed in advance on cross-validation folds, never on the official validation split |
| E5 | **Module decisions on 128 images** | Gates neither powerful (a real +0.5 passes 55 %) nor protected from chance (a useless module passes 25 %) | Grouped 5-fold cross-validation (approved 2026-12-05, not yet run): every class evaluated on about 11× more boxes |
| E6 | **ECR-Frac judged on the wrong goal** | The only both-metric gain (+1.0 / +0.8) was dropped | Re-test it for clean accuracy (Stage 1b) |
| E7 | **SOTA never reproduced** | We compared our validation numbers with LiteFracNet numbers of unknown split and unverifiable protocol | Re-implement LiteFracNet under our protocol (Stage 1a) |
| E8 | **From-scratch protocol adopted for comparability with one paper** | With 449 source images, training from scratch maximises noise and makes architecture irrelevant; the base article used pretrained weights | Report both regimes; the paper's main regime can be pretrained if all baselines are re-trained under it |
| E9 | **mAP50-95 treated as equally movable as mAP50** | Most failures were mAP50-95 losses at the label ceiling (F3) | Keep both metrics (your requirement) but design for recall without loosening boxes, and report AP75 to show where the gain sits |

What we did right, and should keep: multiple seeds, identical-model controls, rules fixed before results, every
negative result recorded, public code. These are the reasons we "fail" where single-run papers "succeed", and they are
what makes a paper defensible in review.

---

## Part 6 — Recommended path to a defensible SCI Q2/Q3 novel-method paper

**Design principle.** On HBFMID, gains come from *knowledge and regularisation* (what the model learns from little data),
not from architecture (F1). The method's novelty should be in training (consistency, fracture prior, distillation), and
its evidence should come from 5 paired seeds on the official split **plus** grouped 5-fold cross-validation **plus**
FracAtlas, with a re-implemented LiteFracNet as the state-of-the-art comparator.

### Stage 1 — two decisive experiments (about 1 week, about 15 GPU-hours)

| Step | What | Cost | Rule fixed now (before results) |
|---|---|---|---|
| 1a | **Re-implement LiteFracNet** (C3-CFormer, C2Mona, OFPN, FED-Head from the paper's description and public code of ConvFormer, Mona, OmniKernel, SPDConv) and train it under our protocol, 3 seeds | 2–3 days of code + ≈ 5 GPU-h | Reproduced if mean ≥ 92.5 mAP50. Either way it becomes our same-protocol SOTA row |
| 1b | **Confirm ECR-Frac (evidence-conditioned region/context consistency)**: seeds 3 and 4 for ECR-M (full ECR-Frac) and for the pretrained YOLO11n baseline | ≈ 5 GPU-h | Confirmed if the 5-seed paired mean gain is ≥ +0.8 mAP50 and ≥ +0.5 mAP50-95, with mAP50 positive in ≥ 4 of 5 seeds |
| 1c | **Grouped 5-fold cross-validation of the baseline** (the reference for every later module decision) | ≈ 5 GPU-h | — |

### Stage 2 — one integrated method, built on what Stage 1 confirms

* **If ECR-Frac confirms (most likely useful outcome):** core = evidence-conditioned consistency training (ours, novelty
  check passed on 2026-12-01), plus fracture-prior initialisation from GRAZPEDWRI-DX as the generalisation component
  (FracAtlas ×2–3 in every seed), with a fine-tuning schedule fixed on cross-validation folds (fixing E4). Ablation:
  baseline → + region/context consistency → + fracture prior, each on 5-fold cross-validation and 3 official seeds.
* **If LiteFracNet reproduces (≥ 92.5):** architecture does matter for that design; we add our training components on top
  of its strongest part (the cross-scale neck) and compare against the re-implemented LiteFracNet.
* **If neither:** the evidence shows that no method can be proven better than YOLO11n on HBFMID's official split under
  honest evaluation. The paper then becomes the generalisation-centred method paper (option A of 2026-12-08), with
  HBFMID reported as non-inferior and the re-implementation result as a finding.

### Stage 3 — final evidence (about 1 week)

Full method vs YOLO11n vs re-implemented LiteFracNet: 5 paired seeds on the official split (validation **and** the
untouched test split, both reported), grouped 5-fold cross-validation, FracAtlas zero-shot, mAP50, mAP50-95, AP75,
per-class AP with box counts, parameters, GFLOPs, FPS; paired t-tests and bootstrap intervals. LiteFracNet's published
93.46 is cited as "reported (protocol and split not fully specified, no code)".

### Odds (my judgement from the evidence above)

| Outcome | Chance |
|---|---|
| ECR-Frac confirms at 5 seeds | 35–45 % |
| LiteFracNet re-implementation reaches ≥ 92.5 | 25–35 % |
| At least one of the two, so a method that beats our YOLO11n in both metrics exists | about 50–60 % |
| Our final method's mean exceeds LiteFracNet's *reported* 93.46 on validation | < 15 % |
| Our final method beats the *re-implemented* LiteFracNet under identical settings | likely if ECR-Frac confirms and LiteFracNet does not reproduce |

### Why this is defensible for SCI Q2/Q3/Q4

A reviewer will accept: a fracture-specific training method; gains confirmed with 5 paired seeds **and**
cross-validation (stronger than any HBFMID paper); a same-protocol re-implementation of the state of the art; and a
large, repeatable generalisation gain on FracAtlas. Suitable venues for this evidence level: Applied Sciences, Sensors,
Diagnostics, BMC Medical Imaging, Journal of Imaging Informatics in Medicine, Biomedical Signal Processing and Control
(JCR quartiles to be verified at submission).

---

## Sources (crawled 2026-12-08)

* LiteFracNet: https://www.mdpi.com/2076-3417/16/15/7484
* Parvin & Rahman 2024 (base article): https://doi.org/10.1007/s10489-024-05588-7
* HBFMID papers inventory: `literature/HBFMID_Literature.json`, `literature/03_LITERATURE_REVIEW_AND_GAPS.md`
* ResYOLO11: https://www.nature.com/articles/s41598-026-41782-y
* FracDetNet: https://arxiv.org/abs/2509.23416 · Fracture-YOLO: https://arxiv.org/abs/2509.23408 · ASC-YOLO: https://doi.org/10.3390/app15169031
* Varoquaux & Cheplygina 2022: https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663
* Bosma et al. 2024: https://proceedings.mlr.press/v227/bosma24a/bosma24a.pdf
* Seed variance and false superiority claims: https://arxiv.org/abs/2511.02453
* Bouthillier et al. 2021: https://arxiv.org/abs/2103.03098 · Musgrave et al. 2020: https://arxiv.org/abs/2003.08505
* Localization Distillation (Zheng et al., CVPR 2022): https://arxiv.org/abs/2102.12252
* Crack-image pretraining for fracture YOLO: https://ieeexplore.ieee.org/abstract/document/10838409
* FGBVD-KD fracture distillation: https://pure.nwpu.edu.cn/zh/publications/fgbvd-kd-frequency-guided-bias-variance-decomposition-knowledge-d/
