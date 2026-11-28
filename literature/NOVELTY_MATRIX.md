# Novelty Matrix — I1 (MF-YOLO)

**Date:** 2026-11-28 · **Phase:** P2 novelty lock · **Gate G2 verdict:** **PASS, with a clearly scoped contribution** (see §4).
**Method:** full text read where open (arXiv HTML), publisher pages otherwise; marked per row. Searches on 2026-11-28 (search log in §5).

---

## 1. What exactly MF-YOLO claims (mechanism elements)

| Code | Element |
|---|---|
| E1 | Single-stage, anchor-free dense detector (YOLO11/YOLOv8) — subtype scoring inside the detector, not a second-stage classifier |
| E2 | Class score = product of conditional factors: fracture-ness × group × pattern-in-group |
| E3 | A **cross-cutting binary modifier** (displacement) multiplied in only where defined — the factor graph is a tree **plus** an attribute, not a pure tree |
| E4 | Factors defined by published fracture classification standards (AO/OTA 2018; AO paediatric PCCF) — a clinical, not visual or lexical, taxonomy |
| E5 | Composed probabilities fed back as pseudo-logits so the modern task-aligned assigner, BCE, NMS and mAP work unchanged |
| E6 | Long-tail correction applied to the conditional factors (logit adjustment on group and pattern softmaxes) |
| E7 | Masked auxiliary supervision of factors (undefined attributes not penalised) |
| E8 | Root factor reused as a class-agnostic fracture score for cross-dataset (FracAtlas) zero-shot evaluation |
| E9 | Random-grouping control and mapping-sensitivity runs to show the clinical structure (not generic sharing) causes the gain |

## 2. Closest works, element by element

✓ = has it · ~ = partly · ✗ = no

| Work (venue, year) · access | Task / data | E1 | E2 | E3 | E4 | E5 | E6 | E7 | E8 | E9 | Key difference from MF-YOLO |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **YOLO9000 / WordTree** (Redmon & Farhadi, CVPR 2017) · known full text | Generic objects, COCO + ImageNet | ✓ (YOLOv2, anchor-based) | ✓ objectness × conditional softmaxes along a WordNet tree | ✗ | ✗ (lexical WordNet) | ✗ (softmax + objectness, pre-TAL) | ✗ | ~ (back-prop only up the tree for classification-only images) | ✗ | ✗ | **Closest mechanism.** MF differs by E3, E4, E5, E6, E8, E9 and the medical setting. Must be cited and discussed. |
| **hYOLO** (Tsenkova et al., arXiv 2510.23278, 2025) · full text | Grocery items, synthetic, balanced | ✓ YOLOv8 | ✗ separate per-level classifiers + consistency penalty; no product | ✗ | ✗ (visual/store categories) | ~ (BCE per level) | ✗ (balanced data) | ✗ | ✗ | ✗ | Per-level heads with a penalty, not a factor product; no long tail; non-medical. |
| **Towards Long-Tailed 3D Detection** (Peri et al., CoRL 2022) · abstract | LiDAR 3D detection, nuScenes | ✓ | ~ hierarchical losses for common-vs-rare sharing | ✗ | ✗ | ✗ | ✓ (long-tail goal) | ✗ | ✗ | ✗ | Shows hierarchy helps rare classes in detection — supports our premise; different domain and formulation. |
| **Deep Realistic Taxonomic Classifier** (Wu et al., ECCV 2020) | Long-tail image classification | ✗ | ✓ taxonomy-based | ✗ | ✗ | ✗ | ✓ | ~ | ✗ | ✗ | Classification only. |
| **Balanced Group Softmax** (Li et al., CVPR 2020) | Long-tail detection, LVIS | ✓ (two-stage) | ✗ groups by frequency, not semantics | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | Frequency groups, not a semantic factor product. Use as related work. |
| **Logit adjustment** (Menon et al., ICLR 2021) | Long-tail classification | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | We reuse it as a component (E6); baseline L3 tests it alone. |
| **Krause, Heinrich & Keuth** (arXiv 2512.14196, BVM 2026) · full text | Paediatric wrist (GRAZPEDWRI-DX), AO-derived morphology | ✗ (YOLOv10x detector trained separately + ResNet18 patch classifier) | ✗ flat 5-class | ✗ | ✓ AO-derived morphology (with radiologists) | ✗ | ~ (loss weighting, oversampling) | ✗ | ✗ | ✗ | Two-stage, flat; confirms AO-morphology at box level is of current interest. |
| **SCFAST-YOLO** (Wang et al., Front. Med. 2025) · full text | CT distal radius, AO A/B/C | ✓ YOLOv8 | ✗ flat AO classes | ✗ | ✓ AO types | ✗ | ✗ | ✗ | ✗ | ✗ | Decoupled cls/reg head, no factorization. |
| **Pate et al.** (arXiv 2504.10889, 2025) · abstract | CT rib fractures | ✗ (classification) | ~ hyperbolic hierarchy embedding | ~ multi-label attributes incl. displacement | ✓ clinical attributes | ✗ | ✗ | ✗ | ✗ | ✗ | Classification with embeddings, not detection. |
| **Hierarchical YOLOv9 on HBFMID** (ICDSBS 2025) · abstract only | HBFMID + extra X-rays | ✓ | ~ sequential bone-type → fracture | ✗ | ✗ (anatomy) | ✗ | ✗ | ✗ | ✗ | ✗ | Anatomy hierarchy, two steps, extra data. |
| **Hierarchical pulmonary lesion classification** (arXiv 2010.04049) | CT lung lesions | ✗ | ~ per-level softmax + leaky nodes | ✗ | ✓ pathology taxonomy | ✗ | ✗ | ✗ | ✗ | ✗ | Classification; medical taxonomy precedent. |
| **LiteFracNet** (Applied Sciences 2026), **FDEA-Net** (Mathematics 2026), **Fracture-YOLO**, **FracDetNet** (arXiv 2025) | Fracture detection | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ (FDEA-Net tested on HBFMID from other training data) | ✗ | Architecture modules; orthogonal to MF (MF can be added to them). |

## 3. What is new and what is not (honest)

**Not new (must be cited, not claimed):**
* Multiplying conditional probabilities along a class tree inside a detector (YOLO9000, 2017).
* Using hierarchies to help rare classes (Peri et al. 2022; Wu et al. 2020).
* Logit adjustment for long-tail (Menon et al. 2021).
* AO-based morphology labels for fractures (Krause et al. 2025; SCFAST-YOLO 2025).

**New in combination and setting (what we claim):**
1. A **literature-grounded fracture-morphology factorization** (AO/OTA + PCCF) inside a modern anchor-free single-stage detector, with a **cross-cutting displacement modifier** (tree × attribute), for fine-grained, long-tailed fracture subtype detection. No prior work found does this for fractures or uses a non-tree factor graph in a YOLO head.
2. A **drop-in formulation compatible with task-aligned assignment** (pseudo-logits), so the head plugs into YOLOv8/YOLO11 without changing assigner, loss or evaluation; shown on three detectors.
3. **Long-tail-corrected conditional factors** and masked factor supervision, with controlled evidence (random-grouping control, mapping sensitivity, standard long-tail baselines) that the **clinical structure** drives the gain.
4. The first HBFMID study with an **external, zero-shot generalization test** (FracAtlas) of the fracture-ness factor.

## 4. Gate G2 decision

**PASS — proceed with I1**, with the contribution scoped as in §3. Implications:
* The paper is a **domain-specific method + rigorous evaluation** paper, not a "new probability theory" paper. This fits Q3/Q4 applied journals (and Q2 if results are strong).
* YOLO9000/WordTree must appear in related work and the method section, with an explicit comparison (our factor graph is not a tree; we use sigmoid pseudo-logits with task-aligned assignment; we correct for the long tail).
* Add a **"WordTree-style" control** (tree only: fracture-ness × group × pattern, displacement as two separate patterns, no logit adjustment, no auxiliary losses). This is ablation A3+A4+A5 combined; it shows what our additions bring beyond the 2017 mechanism. Added to the experiment registry as **W1**.

## 5. Search log (2026-11-28)

| Query (abridged) | Useful hits |
|---|---|
| HBFMID 2026 YOLO novel method (extended) | No new HBFMID method beyond the inventory |
| hierarchical fracture morphology displacement factorized head YOLO | Krause 2025, Pate 2025, SCFAST-YOLO, hYOLO |
| attribute-based compositional head long-tail detection | CZSL works, LOCE, BAGS (no detection attribute factorization) |
| hierarchical softmax conditional probability detection head medical taxonomy long-tail (extended) | Peri 2022, DRTC 2020, BAGS 2020, pulmonary lesion hierarchy, LoGex |
| fracture detection displacement attribute multi-task YOLO | No displacement-attribute detector found |
| HBFMID 2026 hierarchical / taxonomy / long-tail | Nothing new on HBFMID |
| Hierarchical YOLOv9 fracture Grad-CAM++ (exact title) | Full text not found; abstract-level only |
