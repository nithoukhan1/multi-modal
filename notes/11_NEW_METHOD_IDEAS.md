# 11 — How we get a new-method paper on HBFMID: analysis and ranked ideas

**Date:** 2026-12-03 · **Your goal (fixed):** a novel-method SCI JCR Q2/Q3 article on HBFMID. Codes: `docs/GLOSSARY.md`.

---

## 1. Why do published HBFMID method papers report big gains — and what does it mean for us?

| Paper (verified) | Protocol | How the gain was shown |
|---|---|---|
| LiteFracNet (Chen, Wang & Lu 2026, *Applied Sciences*) | From scratch, 300 epochs, SGD, official split | Ablation table: **single runs**; main claim also over **5 paired seeds** (YOLO11 90.03 ± 0.31 vs 93.46 ± 0.34 mAP50, paired t-test p < 0.001). **mAP50 only**, no mAP50-95; **no code**; the same precision value (93.59%) appears in several different tables |
| BF-YOLOv11n (Zhang & Ji 2025, *Sensors*) — not HBFMID, but the same type of paper | 200 "iterations", own random 7:2:1 split of merged datasets | **Single runs**; +1.24 mAP50; no mAP50-95; no seeds |
| Other HBFMID papers in your inventory (YOLO benchmarks, "improved YOLOv11" with K-fold, 97–99% claims) | Mostly single runs, several with their own re-splits or K-fold | Single numbers; protocols often unclear |

**What our own measurements show:**
* Seed-to-seed spread on HBFMID validation: ± 0.9 mAP50 points (from scratch) and ± 1.2 (pretrained); picking the best epoch adds more spread.
* Five very different YOLO generations trained the same way land within ± 1.3 mAP50 of each other.
* So a **single-run** difference of 1–3 mAP50 points can appear by chance. That is why most published gains look large.

**What this means for us — the honest, workable standard:**
1. A new-method paper on HBFMID **is achievable**. Reviewers at Q2/Q3 venues (e.g. *Applied Sciences*, *Sensors*, *Diagnostics*) accept a well-motivated method whose gain is shown with **5 paired seeds and a paired t-test**, as LiteFracNet did. That is stronger evidence than most published HBFMID papers.
2. We do **not** need +3 points. A consistent **+1 to +2 mAP50 over 5 paired seeds** (p < 0.05), with mAP50-95 not worse, plus clean ablations, is a publishable method result.
3. Our earlier screening rule ("≥ +2 in every seed of 3") was deliberately strict to save GPU time. MF-YOLO and ECR-Frac did not fail because of that strictness: MF-YOLO from scratch *lost* 2.4 mAP50-95 points in every seed, and ECR-Frac was below the simple baseline on every corruption family.
4. We keep the same protocol as LiteFracNet (from scratch, 300 epochs, mAP50 as the headline metric) so our numbers are directly comparable, and we add mAP50-95 (which they do not report).

## 2. Where do new-method ideas come from?

A defensible new method combines three sources:
1. **Failure analysis on this dataset** (our own measured evidence — reviewers value this most).
2. **Domain knowledge** (what a fracture looks like; how clinicians classify it).
3. **Transfer from a neighbouring field** where a similar problem was solved (e.g. crack detection, keypoint/heatmap detection), adapted to fractures.

**Our measured failure modes on HBFMID (all 3-seed evidence):**
* **Localisation is the bottleneck, not classification.** Once a fracture is found, its subtype is right 95–99% of the time; but mAP50-95 is only ≈ 0.50 (boxes are imprecise) and recall is ≈ 0.82–0.87.
* **Fracture evidence is local.** Corrupting only the 4.6% of the image around the fracture removes up to half of the detections; a same-size random patch does nothing (region-vs-context diagnostic).
* **A shared "is there a fracture here" signal raises recall.** MF-YOLO from scratch raised recall by +5 points in every seed; it failed only because box precision dropped.
* **From scratch, the network learns from only 1,347 images with one box each on average** — very little supervision per image.

## 3. Ranked candidate ideas

### Rank 1 — FEH-YOLO: training-only Fracture-Evidence Heatmap supervision (recommended)
* **Idea:** from each fracture box we build a soft "fracture-evidence" heatmap (an elliptical Gaussian matching the box's size and aspect ratio). A tiny training-only head on the high-resolution neck features (P3, P4) learns to predict this map. Its loss teaches the shared features *where* fracture evidence is, densely, at every pixel. The head is deleted after training: **zero inference cost**, the deployed model is a plain YOLO11n.
* **Why it should help (built on our evidence):** localisation is the bottleneck; evidence is local; from-scratch training is supervision-starved — dense per-pixel supervision adds far more training signal per image than one box.
* **Inspiration (verified):** TDDC-YOLO (wood-crack detection, 2026) uses a training-only crack-centreline heatmap + direction-field branch; Ultralytics YOLO26 (2026) uses a training-only segmentation branch removed at inference; CenterNet (Zhou et al., 2019) heatmap supervision for detection; mandibular-fracture work notes that boxes alone miss fracture shape.
* **Novelty check (2026-12-03):** no fracture-detection paper found with a training-only, box-derived evidence-heatmap branch; closest are crack detection (non-medical) and general YOLO26 segmentation. Novelty claim: *box-derived fracture-evidence heatmap supervision, motivated by a region-vs-context evidence analysis, for data-limited from-scratch fracture detection, at zero inference cost.*
* **Cost:** ~1 day of code; 3 runs × ~1 h for screening.
* **Odds of a publishable gain:** moderate (≈ 30–40%).

### Rank 2 — MF-YOLO v2: recall-preserving factorized head
* **Idea:** keep the shared fracture / group / pattern factorization that raised recall (+5 points, every seed), but stop it from hurting box precision: the task-aligned label assignment and box regression use a separate standard class branch, while the factorized scores are trained alongside and used for ranking at inference.
* **Inspiration:** our own MF-YOLO result; TOOD task alignment (ICCV 2021); objectness-plus-hierarchy detectors (TARO, 2025).
* **Novelty:** builds on our already-checked MF-YOLO novelty (fracture-morphology factorization), now with a decoupled design.
* **Cost:** ~1 day; 3 runs. **Odds:** ≈ 25–35%.

### Rank 3 — LiteFracNet neck rebuild and improvement (C2b)
* **Idea:** rebuild LiteFracNet's cross-scale neck (SPDConv + OmniKernel + fusion), check whether its reported +2.5 reproduces, then design an improved neck.
* **Inspiration:** LiteFracNet (2026); OmniKernel (AAAI 2024, public code); SPDConv (2022, public code).
* **Cost:** ~3 days; 3 runs. **Odds:** ≈ 25–35%; highest engineering risk (no code).

## 4. Go/no-go plan

| Step | What | Gate |
|---|---|---|
| 1 | Implement Rank 1 (FEH-YOLO) and Rank 2 (MF-YOLO v2) with unit tests (~2 days) | Tests pass, smoke runs pass |
| 2 | Screening: each idea from scratch, seeds 0–2 (6 runs ≈ 6 GPU-h), compared with the existing YOLO11n scratch baseline seeds 0–2 | Continue an idea if its paired mean gain is ≥ +1.0 mAP50, mAP50-95 not lower, and at least 2 of 3 seed pairs positive |
| 3 | Confirmation: winner + baseline with seeds 3–4 (5 seeds total), ablations, parameter-matched control | Paired t-test p < 0.05 on mAP50 over 5 seeds |
| 4 | If both fail step 2 | Go to Rank 3 (LiteFracNet neck) |
| 5 | Paper: method + ablations + robustness + comparison with LiteFracNet's published numbers (same protocol) | Test set evaluated once at the end |

The robustness-benchmark material (corruption augmentation, region-vs-context diagnostic) becomes supporting analysis inside the method paper rather than a separate paper.
