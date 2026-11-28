# 04 — Candidate Novel Ideas (Phase 1 output, for your decision)

**Date:** 2026-11-28 · **Status:** PROPOSED — not locked. Please choose before Phase 2 (framework design).
**Inputs:** data report (`01_DATA_REPORT.md`), base article review (`02_BASE_ARTICLE_SUMMARY.md`), literature gaps G1–G7 (`../literature/03_LITERATURE_REVIEW_AND_GAPS.md`), and your earlier concepts in `..\..\HMFMID\` (LiteFracNet extension, ECR-Frac, CM-FracNet).

## How I judged the ideas

| Criterion | Question |
|---|---|
| Grounded | Is it motivated by a measured property of HBFMID, not a generic trick? |
| Novel | Did the 2026-11-28 search find the same mechanism already published? |
| Feasible | Can it be trained and ablated on Kaggle (T4 / P100, ~30 GPU-h per week)? |
| Defensible | Will a Q2/Q3 reviewer accept the evidence, given the small, long-tailed test set? |

Compute estimates assume YOLO11n/s at 640 px on 1,347 training images. A YOLO11n run of ~200 epochs is roughly 1–2 GPU-hours on a T4 (estimate, to be measured in the first baseline run).

---

## I1 — Morphology-Factorized detection head for long-tailed fracture subtypes  ⭐ Recommended

**Working title:** *MF-YOLO: A Morphology-Factorized Detection Head for Long-Tailed Fracture Subtype Detection in Mixed-Modality Images*

**Gap addressed:** G1 (label structure ignored), G2 (long tail), G5 (Healthy semantics), and with the evaluation design G3 (external test).

**Key observation.** The ten HBFMID classes are not independent. They follow the clinical AO/OTA morphology logic:

| AO-style group | HBFMID classes | Train boxes in group |
|---|---|---:|
| Simple fracture (single line) | Transverse, Transverse Displaced, Oblique, Oblique Displaced, Spiral | 1,206 |
| Multifragmentary | Comminuted, Segmental | 186 |
| Incomplete / fissure | Greenstick, Linear | 102 |
| No fracture | Healthy | 54 |

and **displacement** is a modifier shared by Transverse and Oblique (displaced: 972 boxes; not displaced: 168). The rare classes (Segmental 18, Linear 21 training boxes) sit inside groups that have many more examples. A flat 10-way sigmoid head cannot share that information.

**Mechanism (proposed).** Replace the flat classification branch of a YOLO detection head with a factorized one, per anchor:

1. **Fracture-ness** `s_f = σ(z_f)` — shared by all 9 fracture classes; Healthy gets its own score `s_h = σ(z_h)`.
2. **Group** `p(g) = softmax(z_g)` over {simple, multifragmentary, incomplete}.
3. **Pattern within group** `p(k | g) = softmax(z_k^g)` (e.g., transverse / oblique / spiral inside "simple").
4. **Displacement** `p(d) = σ(z_d)`, used only where the label defines it (transverse, oblique).

Composed class score, e.g. `P(Oblique Displaced) = s_f · p(simple) · p(oblique | simple) · p(d)`; `P(Segmental) = s_f · p(multi) · p(segmental | multi)`. The ten composed scores go into the **standard** YOLO assigner, NMS and mAP evaluation, so results stay comparable with all HBFMID papers.

Training: standard BCE on the composed scores (keeps the task-aligned assigner unchanged) + masked auxiliary losses on group / pattern / displacement (unknown attributes are not penalised) + a prior-corrected (logit-adjusted) group softmax for the long tail. A learnable gated residual flat logit is an ablation, to show the factorization itself carries the gain.

**Why it can work.** Rare patterns receive gradient through the shared fracture-ness and group factors; displacement is learned from 1,140 boxes and reused by both line patterns; Healthy's giant boxes no longer compete with fracture subtypes in one softmax-free head.

**Novelty check (closest work):** hYOLO (generic tree hierarchy in YOLOv8, non-medical), Hierarchical YOLOv9 on HBFMID (anatomy → fracture, sequential, extra data), Krause et al. 2025 (AO codes per box, two-stage patch classifier), SCFAST-YOLO 2025 (flat AO classes, decoupled head), Pate et al. 2025 (rib attributes, classification). **None factorizes subtype into clinically defined, partially supervised morphology attributes inside a single-stage dense detector.** Planned in Phase 2: full-text check of hYOLO and Krause et al.

**Evaluation design (makes it defensible):**
* Publisher split (comparability): mAP50, mAP50-95, **fracture-only macro AP**, **tail-class AP** (Linear, Segmental, Greenstick, Oblique, Spiral), per-class support, 3 seeds, mean ± SD, paired differences.
* **External test on FracAtlas** (local, 717 fractured + 3,366 normal radiographs, never trained on): class-agnostic AP50 using `s_f`, false positives per normal image. The fracture-ness factor gives this for free; flat heads need max-over-classes.
* Modality-stratified results (MRI-named vs other).

**Experiment matrix (minimum):** YOLO11n flat (baseline) · + class-weighted / focal BCE · + EQLv2-style re-balancing · flat + auxiliary group head (hierarchy control) · **MF head** · MF w/o fracture-ness · MF w/o displacement sharing · MF with random grouping (tests that the clinical grouping matters). Repeat on YOLO11s or YOLOv8n to show it is detector-agnostic. ≈ 10 configs × 3 seeds ≈ 30–45 GPU-h, i.e. 1.5–2 Kaggle weeks.

**Risks:** displacement and groups are derived from class names and justified by published standards (AO/OTA 2018, AO paediatric PCCF); no clinician is available, so a random-grouping control and a sensitivity analysis on the uncertain Linear placement test the mapping with data. Gains on a tiny test set may be noisy → rely on validation + seeds + external test. Parameter/FLOP overhead is negligible (a few 1×1 conv channels), which is a selling point but makes "lightweight architecture" claims irrelevant.

**Relation to your CM-FracNet concept:** this is a generalisation of it. CM-FracNet factorized only two pairs (Oblique, Transverse ± displaced; 4 of 10 classes). MF adds the AO-style group level (helps Segmental, Linear, Greenstick), a shared fracture-ness root (enables the external test), and long-tail prior correction.

**Suggested journals (verify JCR before submission):** *Biomedical Signal Processing and Control*, *Computers in Biology and Medicine* (Q1/Q2 risk), *Journal of Imaging Informatics in Medicine*, *Applied Intelligence* (base paper venue), *Applied Sciences*, *Diagnostics*.

| Grounded | Novel | Feasible | Defensible |
|---|---|---|---|
| High | Medium–High | High | High (with external test) |

---

## I2 — Modality-debiased fracture detection (shortcut removal)

**Gap:** G4. 55% of Comminuted boxes are in MRI-named images; no other class is MRI-heavy. A detector can learn "MRI → Comminuted".
**Mechanism:** add a modality head on neck features with gradient reversal (or a modality-conditioned normalisation), so subtype features carry less modality information; evaluate with modality-stratified AP and a "modality-swap" diagnostic.
**Novelty:** cross-modality (X-ray/MRI) debiasing inside a detector was not found; domain-adversarial training exists for X-ray→X-ray classification (arXiv 2611.13308).
**Problems:** no released modality labels (only 202 MRI-named images; the rest must be inferred), only 10 MRI test images and 9 Comminuted test boxes → the effect would be hard to prove statistically.

| Grounded | Novel | Feasible | Defensible |
|---|---|---|---|
| High | Medium–High | Medium | Low–Medium |

Best used as a **diagnostic section** inside I1's paper rather than a stand-alone paper.

---

## I3 — Class-agnostic fracture-ness + cross-dataset generalisation (HBFMID → FracAtlas)

**Gap:** G3, G5. Decouple "is there a fracture here" from "which subtype", train on HBFMID only, test localisation zero-shot on FracAtlas (and false alarms on its 3,366 normals).
**Novelty:** low–medium as a method (decoupled objectness exists); strong as an **evaluation contribution** since no HBFMID paper does an external test.
**Recommendation:** fold into I1 (it is I1's root factor + evaluation).

| Grounded | Novel | Feasible | Defensible |
|---|---|---|---|
| High | Low–Medium | High | High |

---

## I4 — ECR-Frac: evidence-conditioned region/context consistency (your earlier concept)

**Mechanism:** teacher–student consistency under region vs context perturbations, with separate reliability weights for localisation and subtype.
**Assessment:** interesting, but (a) close to existing degradation-aware and contextual-consistency distillation (CVPR 2022 LD/FGD, CVPR 2026 contextual consistency, Sci. Rep. 2026 degradation-aware distillation), so novelty depends on fine details; (b) ~2–3× training cost (teacher + paired views); (c) robustness to synthetic corruption is a weaker clinical argument on a dataset whose main problem is the long tail.

| Grounded | Novel | Feasible | Defensible |
|---|---|---|---|
| Medium | Medium (uncertain) | Medium | Medium |

Keep as reserve.

---

## I5 — LiteFracNet extension (OFPN neck redesign; your earlier "AFR-FracNet")

**Mechanism:** improve LiteFracNet's cross-scale neck with a cheaper structure-aware interaction.
**Assessment:** the most common publication route on HBFMID, but (a) LiteFracNet code is not publicly verified, so we must reconstruct four modules first (high engineering risk); (b) reviewers increasingly reject "module stacking" papers; (c) gains of 1–2 mAP points on a 64-image test set are hard to show as significant. Note that I1 is a head change and can later be **plugged into** LiteFracNet if it is reproduced — the two are complementary.

| Grounded | Novel | Feasible | Defensible |
|---|---|---|---|
| Low–Medium | Medium | Low–Medium | Medium |

---

## Recommendation

**Choose I1 (MF-YOLO), with I3 as its built-in external evaluation and I2 as a diagnostic section.**

Step-by-step reasons:
1. It is the only idea derived directly from the **structure of the HBFMID label space** (gap G1), which no HBFMID paper has exploited.
2. It attacks the dataset's **measured weakness** — the 35:1 long tail and the weakest classes in the base paper (Greenstick 0.68, Comminuted 0.82, Transverse Displaced 0.86 mAP50).
3. It is **cheap**: a head change with negligible FLOPs; full ablations fit in ~2 Kaggle weeks.
4. It comes with a **generalization story** on the official split: external FracAtlas test + multiple seeds, which answers the usual reviewer question "does it work beyond this dataset?".
5. It is **detector-agnostic**: works on YOLO11n/s, YOLOv8, and later LiteFracNet, so it does not depend on reconstructing unpublished code.

## Decision needed from you

1. Pick the main idea: **I1 (recommended)**, I4, I5, or another.
2. FracAtlas as the external generalization set: approved 2026-11-28.
3. Mapping is justified from literature + random-grouping control (no clinicians available, 2026-11-28).

Once you decide, Phase 2 = framework: exact head equations, tensor shapes, loss, assignment interaction, experiment matrix, and Kaggle protocol.
