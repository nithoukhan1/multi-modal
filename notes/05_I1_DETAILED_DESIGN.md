# 05 — Idea I1 in Detail: MF-YOLO (Morphology-Factorized Detection Head)

**Slow, worked-example version:** `06_I1_WALKTHROUGH.md`
**Date:** 2026-11-28 · **Status:** PROPOSED design for discussion (not yet locked; Phase 2 novelty full-text check still pending)
**Working title:** *MF-YOLO: A Clinically Structured, Morphology-Factorized Detection Head for Long-Tailed Bone Fracture Subtype Detection in Mixed-Modality Images*

---

## Part 1 — The idea in plain words

**Problem.** HBFMID has 10 classes, but a normal YOLO head treats them as 10 unrelated yes/no questions ("is this Comminuted?", "is this Segmental?", ...). Rare classes (Segmental 18, Linear 21 training boxes) then learn from almost nothing, and confusable pairs (Oblique vs Oblique Displaced) are learned separately.

**Observation.** The 10 names are not unrelated. Orthopaedic surgeons describe a fracture by a few independent questions (AO/OTA logic):

1. Is there a fracture at all?
2. What group is it? **simple** (one line), **multifragmentary** (several pieces), or **incomplete** (bone not fully broken)?
3. Which pattern inside that group? (transverse / oblique / spiral; comminuted / segmental; greenstick / linear)
4. Is it **displaced**? (HBFMID only says this for transverse and oblique)

**Idea.** Make the detector answer these questions separately and **multiply** the answers to get the 10 class scores. Then:
* every fracture box teaches question 1 (1,494 boxes instead of 18–630 per class);
* Segmental learns "multifragmentary" together with Comminuted (186 boxes instead of 18);
* Linear and Greenstick share "incomplete" (102 boxes);
* displacement is learned once from 1,140 transverse+oblique boxes and reused by both patterns.

The output is still the standard 10 classes, so the results are directly comparable with Parvin & Rahman, LiteFracNet and every other HBFMID paper.

## Part 2 — The label structure (mapping table)

| ID | HBFMID class | Fracture? | Group | Pattern | Displaced | Train boxes |
|---:|---|:-:|---|---|:-:|---:|
| 0 | Comminuted | yes | multifragmentary | comminuted | — | 168 |
| 6 | Segmental | yes | multifragmentary | segmental | — | 18 |
| 9 | Transverse | yes | simple | transverse | no* | 120 |
| 8 | Transverse Displaced | yes | simple | transverse | yes | 630 |
| 5 | Oblique | yes | simple | oblique | no* | 48 |
| 4 | Oblique Displaced | yes | simple | oblique | yes | 342 |
| 7 | Spiral | yes | simple | spiral | — | 66 |
| 1 | Greenstick | yes | incomplete | greenstick | — | 81 |
| 3 | Linear | yes | incomplete | linear | — | 21 |
| 2 | Healthy | no | — | — | — | 54 |

\* "no" means "not labelled as displaced" (the dataset's plain Transverse/Oblique label), not a clinical guarantee of non-displacement.
"—" means the attribute is undefined for that class and is **not supervised** (masked).
**How the grouping is justified without clinical experts.** The project has no access to radiologists, so the mapping rests on published classification standards plus two built-in experimental checks:

| Group | Source in the literature | Classes |
|---|---|---|
| Simple | AO/OTA classification, diaphyseal type A "simple" = spiral, oblique, transverse (Meinberg et al., *J Orthop Trauma* 2018;32 Suppl 1:S1–S170, doi:10.1097/BOT.0000000000001063; Müller AO classification) | Transverse, Transverse Displaced, Oblique, Oblique Displaced, Spiral |
| Multifragmentary | AO/OTA diaphyseal type C "complex/multifragmentary" = segmental and irregular (comminuted) patterns (same sources) | Comminuted, Segmental |
| Incomplete | AO Pediatric Comprehensive Classification (PCCF): greenstick (D/2) is a separate pattern from complete transverse (D/4) and complete oblique/spiral (D/5) fractures (Slongo et al., *J Pediatr Orthop* 2006;26(1):43–49, doi:10.1097/01.bpo.0000187989.64021.ml) | Greenstick, Linear |
| Displacement modifier | The base paper itself defines displaced vs non-displaced as a separate property of a fracture (Parvin & Rahman 2024, Sec. 1, Fig. 1) | applies to Transverse and Oblique only |

Least certain placement: **Linear** (the base paper defines it as a fracture line along the bone's long axis, a fissure-type line that is not an AO diaphyseal type). Its group is therefore tested, not assumed:

1. **Sensitivity analysis (S1):** re-run the full model with Linear as its own fourth group, and (S2) with Linear inside "simple". If results are stable, the choice does not drive the conclusions.
2. **Random-grouping control (R1):** the same tree shape with classes shuffled across groups. If the AO-based grouping beats random grouping, the structure is shown to help using data, without needing an expert's opinion.

All attributes are derived from the dataset's own class names; no new labels are created and no clinical diagnosis is claimed.

## Part 3 — Framework (architecture)

```mermaid
flowchart LR
  A[Image 640x640] --> B[YOLO backbone<br/>unchanged]
  B --> C[Neck P3/P4/P5<br/>unchanged]
  C --> D[Box branch cv2<br/>DFL regression, unchanged]
  C --> E[MF classification branch<br/>13 factor logits per anchor]
  E --> F1[z_f fracture-ness]
  E --> F2[z_h healthy]
  E --> F3[z_G 3 group logits]
  E --> F4[z_P 7 pattern logits<br/>3 simple, 2 multi, 2 incomplete]
  E --> F5[z_d displacement]
  F1 & F2 & F3 & F4 & F5 --> G[Score composition<br/>log-space]
  G --> H[10 class pseudo-logits]
  H --> I[Standard assigner, BCE loss,<br/>NMS, mAP evaluation]
  F1 --> J[Class-agnostic fracture score<br/>for FracAtlas test]
```

**What changes:** only the classification branch of the detection head. Backbone, neck, box regression, assigner, NMS and evaluation code stay as in Ultralytics. The branch outputs 13 channels instead of 10 (≈ +0.1% parameters; FLOPs effectively unchanged).

## Part 4 — Mathematics

Per anchor (grid cell at each scale), the head outputs 13 logits:
`z_f, z_h ∈ R`, `z_G ∈ R^3`, `z_P^simple ∈ R^3`, `z_P^multi ∈ R^2`, `z_P^incomplete ∈ R^2`, `z_d ∈ R`.

**Step 1 — factor probabilities**

* fracture-ness `s_f = σ(z_f)`, healthy `s_h = σ(z_h)`
* group `π_g = softmax(z_G + τ·log ρ_G)_g` (the `τ·log ρ` term exists only in training; see Step 4)
* pattern within group `π_{k|g} = softmax(z_P^g + τ·log ρ_{P|g})_k`
* displacement `δ = σ(z_d)`

**Step 2 — composed class probability** (computed in log-space for stability)

```
log p(c) = log s_f + log π_{g(c)} + log π_{k(c)|g(c)} + [log δ  or  log(1-δ)  if c ∈ {T, TD, O, OD}]
log p(Healthy) = log s_h
```

Properties that make it sound:
* `p(T) + p(TD) = s_f · π_simple · π_transverse|simple` — the displacement split never changes the total "transverse" belief.
* Summing over all 9 fracture classes gives exactly `s_f`, so `s_f` is a proper class-agnostic "fracture here" score.

**Step 3 — plug into the unchanged YOLO pipeline (the key engineering trick).**
Ultralytics' loss and assigner expect *logits* and apply `sigmoid` themselves. We therefore output the pseudo-logit

```
ℓ(c) = log p(c) − log(1 − p(c))      so that  σ(ℓ(c)) = p(c)  exactly.
```

(computed as `log p − log(−expm1(log p))`, clamped to avoid ±∞.) The task-aligned assigner, the BCE classification loss with IoU-aware soft targets, NMS, export and mAP evaluation then work without modification.

**Step 4 — long-tail correction (logit adjustment).**
`ρ_G` and `ρ_{P|g}` are the training-set box frequencies of groups and patterns. Adding `τ·log ρ` to the logits during training only (Menon et al., ICLR 2021, "logit adjustment") makes the model learn balanced factors; at inference the term is removed, which raises rare groups/patterns. `τ` (e.g. 1.0) is chosen on validation.

**Step 5 — loss**

```
L = λ_box·L_CIoU + λ_dfl·L_DFL + λ_cls·L_BCE(ℓ, t)              (standard YOLO loss on composed scores)
    + λ_a·( L_group + L_pattern + L_disp )                          (masked auxiliary factor losses)
```

* `t` = standard soft targets from the task-aligned assigner.
* Auxiliary losses apply only to foreground anchors, weighted by the assigner's target score `q_i`:
  `L_group = Σ_i q_i·CE(z_G,i, g_i) / Σ_i q_i`, `L_pattern` likewise inside the true group,
  `L_disp = Σ_{i: c_i∈{T,TD,O,OD}} q_i·BCE(z_d,i, d_i) / Σ q_i`. Undefined attributes contribute nothing.
* Empty sets return a differentiable zero. `λ_a` (e.g. 0.5) is tuned on validation; `λ_a = 0` is an ablation.

## Part 5 — Implementation plan (Ultralytics, local code → Kaggle)

| Step | File (new, in repo `src/mf_yolo/`) | What it does | Test |
|---|---|---|---|
| 5.1 | `taxonomy.py` | The mapping table as tensors: class→group, class→pattern, displacement mask, priors ρ | Every class maps once; only IDs 4,5,8,9 have displacement |
| 5.2 | `head.py` — `MFDetect(Detect)` | Subclass of Ultralytics `Detect`; `cv3` outputs 13 channels; `forward` composes 10 pseudo-logits; in training also returns raw factor logits | Shape test on P3/P4/P5; Σ fracture probs = `s_f`; `p(T)+p(TD)` identity; no NaN at extreme logits, FP16 safe |
| 5.3 | `loss.py` — `MFDetectionLoss(v8DetectionLoss)` | Reuses assigner outputs (`fg_mask`, `target_scores`, assigned class) to add the masked auxiliary losses and training-only logit adjustment | `λ_a=0, τ=0` reproduces the stock loss; gradients reach all 13 channels |
| 5.4 | `model.py` + `mf_yolo11n.yaml` | Registers `MFDetect` so a YAML can say `[..., MFDetect, [nc]]`; custom `DetectionModel.init_criterion` returns `MFDetectionLoss` | Build model, load COCO-pretrained backbone/neck weights, train 2 epochs on 32 images |
| 5.5 | `eval_fracatlas.py` | Runs the trained model on FracAtlas; class-agnostic boxes from `s_f` (or max over 9 fracture classes for flat baselines); AP50 on 717 fractured images; false positives per image on 3,366 normals at the validation-chosen threshold | Sanity run on 20 images |
| 5.6 | `notebooks/kaggle_train.ipynb` | Clones the GitHub repo, `pip install ultralytics==<pinned>`, writes a runtime data YAML pointing to the Kaggle input path, trains one config/seed, saves results + weights to `/kaggle/working` | Run with **Save Version → Save & Run All** |

Pinned stack (to confirm in preflight): Ultralytics 8.3.x/8.4.x, PyTorch on Kaggle default, T4 GPU, `imgsz=640`, `batch=16`.

## Part 6 — Experiments

### 6.1 Common protocol (frozen before any comparison)

* **Data:** official split 1,347 / 128 / 64, unchanged. FracAtlas only as external test.
* **Training:** COCO-pretrained initialisation, 640 px, batch 16, 200 epochs, SGD lr0 0.01, Ultralytics default augmentation, seeds {0, 1, 2}. Same for every model.
* **Model selection:** best epoch by validation fitness (fixed rule). Test set evaluated **once** per frozen model.
* **Metrics:** mAP50, mAP50-95, precision, recall (standard); fracture-only macro mAP50-95 (excludes Healthy); **group-level AP** (simple / multifragmentary / incomplete); **within-pair accuracy** (T vs TD, O vs OD among correctly localised boxes); per-class AP with support counts; params, GFLOPs, latency on T4.
* **Statistics:** mean ± SD over 3 seeds; paired difference vs baseline with 95% CI; per-image bootstrap CI on the 64-image test set.

### 6.2 Experiment matrix

| ID | Model | Purpose |
|---|---|---|
| B1 | YOLOv8n flat | Base-paper family baseline |
| B2 | YOLO11n flat | Main baseline |
| B3 | YOLO11s flat | Capacity reference |
| L1 | YOLO11n + class-weighted BCE | Standard long-tail fix |
| L2 | YOLO11n + focal BCE | Standard long-tail fix |
| L3 | YOLO11n flat + logit adjustment | Is it just the long-tail correction? |
| H1 | YOLO11n flat + auxiliary group head | Is it just multi-task hierarchy supervision? |
| **M1** | **YOLO11n + MF head (full)** | **Proposed** |
| A1 | M1 without fracture-ness root | Value of the shared root |
| A2 | M1 without group level (7-way pattern softmax) | Value of the AO grouping |
| A3 | M1 without displacement factor (4 separate T/TD/O/OD patterns) | Value of shared displacement |
| A4 | M1 without logit adjustment (τ = 0) | Value of long-tail correction |
| A5 | M1 without auxiliary losses (λ_a = 0) | Is the factorization alone enough? |
| S1, S2 | M1 with Linear as its own group / inside "simple" | Sensitivity of the least certain mapping |
| **R1** | **M1 with random grouping** (same tree shape, classes shuffled across groups) | **Key control: does the clinical structure matter, or any sharing?** |
| G1 | M1 on YOLOv8n and YOLO11s | Detector-agnostic |
| X1 | B2, L3, H1, M1 on FracAtlas | External generalization |

Analyses: confusion matrices (flat vs MF), within-pair confusions, MRI-named vs other images (modality-stratified AP), Grad-CAM/EigenCAM examples, reliability of `s_f` as a fracture score.

### 6.3 Compute budget (estimate, to be measured in the first run)

About 18 configurations × 3 seeds ≈ 45–50 runs. A YOLO11n run of 200 epochs on 1,347 images is roughly 1–1.5 GPU-hours on a T4, so ≈ 50–70 GPU-hours, i.e. about 2–3 weeks of Kaggle's weekly GPU quota. Ablations A1–A5 can drop to 2 seeds if needed.

### 6.4 Success criteria (to freeze before running)

1. M1 beats B2 and the strongest of L1–L3 and H1 on fracture macro mAP50-95 (validation, 3-seed mean), with the paired CI above zero.
2. M1 beats R1 (random grouping) → the clinical structure is responsible.
3. M1 is not worse than B2 on overall mAP50 (non-inferiority margin, e.g. −0.5 points).
4. On FracAtlas, M1's `s_f` gives higher class-agnostic AP50 and/or fewer false positives per normal image than B2.

If 1–2 fail, the honest outcome is a negative/analysis paper or a pivot (Part 8).

## Part 7 — Is it defensible for SCI JCR Q3/Q4? (honest assessment)

**Short answer: yes for Q3/Q4, if the experiments in Part 6 come out positive; Q2 is possible but needs more.**

Why it is defensible:
1. **Clear, data-driven motivation.** The problem (35:1 long tail, compositional labels, confusable pairs) is measured on HBFMID, not assumed.
2. **Principled mechanism, not module stacking.** It encodes clinical AO/OTA morphology in the probability model, with exact identities (Part 4) that reviewers can check.
3. **Novel in this setting.** No HBFMID paper uses the label structure. Closest work (hYOLO 2025; hierarchical YOLOv9 on HBFMID 2025; Krause et al. 2025 AO patch classification; SCFAST-YOLO 2025) uses generic trees, anatomy hierarchies, two-stage classifiers or flat AO labels.
4. **Strong controls.** Long-tail baselines, a hierarchy-supervision control, and the random-grouping control answer "is it just more supervision?".
5. **Generalization evidence.** FracAtlas external test, which no HBFMID paper has.
6. **Cheap and reproducible.** Negligible extra FLOPs; open code; runs on free Kaggle GPUs.

What a reviewer will attack, and our answer:

| Likely criticism | Our answer |
|---|---|
| "Hierarchical classification is old (e.g. YOLO9000's WordTree, hierarchical softmax)." | Cite it. Our contribution is a *factor product* (group × pattern × cross-cutting displacement, plus a fracture-ness root) defined by clinical morphology, combined with long-tail correction and exact compatibility with modern task-aligned YOLO training. We show via R1 that the clinical structure, not generic hierarchy, gives the gain. |
| "Attributes come from class names, not clinicians." | The grouping is taken from published standards (AO/OTA 2018 compendium; AO paediatric PCCF) and cited; the random-grouping control R1 and the Linear sensitivity runs S1/S2 test it with data. We claim no clinical diagnosis. |
| "Validation/test have very few rare boxes (Linear 1/0, Segmental 3/0)." | Report group-level AP and within-pair accuracy (well supported: T/TD 79 val boxes, O/OD 37), 3 seeds and bootstrap CIs; do not claim per-class gains for absent classes. |
| "Gain is small." | Pre-register criteria; report all runs; the FracAtlas result and the ablations carry the paper even if mAP50 gains are modest. |
| "Only one subtype dataset." | FracAtlas shows generalization of the fracture-ness factor; acknowledge that no public dataset has the same subtype labels. |

**Where to aim:** Q3/Q4 applied journals (e.g. *Diagnostics*, *Applied Sciences*, *Journal of Imaging Informatics in Medicine*, *Signal, Image and Video Processing*, *Multimedia Tools and Applications*) fit well. Q2 (e.g. *Biomedical Signal Processing and Control*, *Applied Intelligence*) would need clearly positive results on M1 vs all controls, the FracAtlas gain, and ideally the MF head plugged into a second strong detector (e.g. LiteFracNet or RT-DETR). Quartiles change yearly; we will verify the current JCR category and quartile before choosing.

**Main risk:** the improvement may be small because the validation/test sets are small. Mitigation: seeds, bootstrap CIs, group-level metrics, and the external test.

## Part 8 — Fallbacks if results are weak

1. Combine MF with a stronger detector (YOLO11s, or LiteFracNet if reproduced) — the head is plug-in.
2. Add the modality-debiasing diagnostic (idea I2) as an analysis section.
3. Reframe as a rigorous benchmark + analysis paper (long-tail baselines, structure-aware head, external generalization).

## Part 9 — What happens next if you approve I1

1. **Phase 2 (novelty lock):** read hYOLO, Krause et al., SCFAST-YOLO and YOLO9000's WordTree in full; write `NOVELTY_MATRIX.md`.
2. **Phase 3:** freeze the protocol, metrics and success criteria above.
3. **Phase 4:** implement `src/mf_yolo/` with unit tests locally (CPU).
4. **Phase 5:** Kaggle notebook; run B2 first to confirm the baseline (~90% mAP50).
