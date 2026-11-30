> **Copied into the repo on 2026-11-30** from `HMFMID\HBFMID_ECR_Frac_Research_Concept.md` (your earlier concept). Edits: removed the test-set dependence wording (your decision to use the official split as-is). Codes are explained in `docs/GLOSSARY.md` (e.g. D00 = clean validation baseline diagnostic, D01 = whole-image corruption diagnostic, D02 = fracture region vs surrounding context vs random patch diagnostic, Gate ECR-G1 = region-vs-context go/no-go, L03 = Xue et al. 2026 robustness of YOLO fracture detection, L04 = Gu & Chen 2026 degradation-aware distillation, L09 = Li et al. 2026 contextual consistency learning). Novelty check: `notes/08_ECR_FRAC_NOVELTY_CHECK.md`.

# ECR-Frac — Detailed Research Concept

**Proposed title:** Evidence-Conditioned Consistency Learning for Robust and Lightweight Bone Fracture Detection in Heterogeneous Medical Images

**Date:** 2026-11-28  
**Status:** PROVISIONAL — research design, not validated novelty or results  
**Priority:** 1 — preferred candidate, contingent on pilot and novelty audit

## 1. Research problem and gap

Weak or ambiguous fracture evidence may be affected differently by degradation of the annotated region and surrounding anatomy. Uniform corruption augmentation or consistency objectives can enforce subtype confidence even when evidence is weakened. Need to test whether localization and subtype errors respond differently to matched spatial perturbations.

Candidate gap: spatially conditioned, instance-level, task-specific transfer reliability for dense fracture detection. Robustness, foreground/background distillation, teacher–student learning, confidence weighting and degradation-aware learning already exist; their combination is not automatically novel.

## 2. Hypotheses

- H1: Under matched severity and area controls, region and context perturbations produce different localization/subtype error profiles.
- H2: Separate reliability weights for localization and subtype transfer improve corruption robustness beyond equal-budget augmentation and uniform consistency.
- H3: Gains can be obtained without changing inference architecture or adding inference operations; clean performance should not materially deteriorate.

## 3. Shared project protocol

| Item | Policy |
| --- | --- |
| Dataset | Human Bone Fractures Multi-modal Image Dataset (HBFMID) — https://doi.org/10.17632/xwfs6xbk47.1 |
| Split | 1,347 train / 128 validation / 64 test |
| Dataset policy | Use original publisher partition unchanged; verify mounted files, labels and counts in preflight. No repartitioning. Tune on validation only. Treat X-ray and MRI as heterogeneous single-image inputs, not paired fusion. Healthy is an annotated class, not proof of a negative image. |
| Kaggle input | /kaggle/input/datasets/nithoukhan2/hbfmid/ |
| Platform | Kaggle Tesla T4; begin with single GPU device 0. Pin runtime, source version, initialization and training configuration; use Save Version and preserve receipts. Do not reuse previously HBFMID-trained weights. |
| Detector | YOLO11n; LiteFracNet is an optional comparator or second detector only if its implementation can be authenticated or clearly labeled as a reconstruction. |
| Training | Provisional reference: 640 px, batch 16, 300 epochs, SGD, lr0=0.01, momentum=0.937, weight_decay=0.0005, scratch initialization, initial seed 0 (previous LiteFracNet plan). Resolve scheduler, augmentation, NMS, confidence and software differences before freezing; these settings are not yet authorized as exact reproduction. Pilot budgets separate from final matched budgets. Optional pretrained track must have matched controls and be reported separately. |
| Evaluation | Primary metric and decision margins to be frozen before candidate comparisons. Report mAP50 and mAP50–95, AP75, per-class AP, nine-fracture macro AP, precision/recall, false positives per image, parameters, FLOPs, latency and training cost; do not conflate macro AP excluding Healthy with class-agnostic fracture AP. Preserve original class IDs and evaluation semantics. Select checkpoints by predeclared validation metric; no test-driven decisions. Repeated seeds proposed 0,42,123,3407,2030; report paired differences and variability. Optional additional benchmark subject to user approval and compatible task definitions. |

Original class mapping: 0: Comminuted, 1: Greenstick, 2: Healthy, 3: Linear, 4: Oblique Displaced, 5: Oblique, 6: Segmental, 7: Spiral, 8: Transverse Displaced, 9: Transverse.

## 4. Proposed architecture and workflow

Original YOLO11n backbone, neck, P3/P4/P5 head and supervised detection criterion. Frozen teacher trained only on publisher train; student trained on reference/perturbed views. Annotation-guided mask generator and task-specific reliability/consistency losses are training-only. No paired X-ray/MRI input; no additional test annotations required for inference.

1. Train matched YOLO11n reference on original train; freeze validation-selected teacher. Record teacher quality and seed.
2. Generate appearance-only paired views after a shared geometric transform. Build ROI union from fracture boxes plus fixed protective margin, feather masks; context mask is complement. Keep coordinates fixed and avoid region/context overlaps. Include Healthy separately in normal supervised detection; no unverified negative-image assumptions.
3. Sample mild, moderate predeclared blur/noise/contrast/downsampling transformations. Use same operator/severity in region and context versions, include whole-image corruption and area-matched random-mask controls. Audit affected area, boundary artifacts and clipping.
4. Compute teacher outputs on clean view (and perturbed view under no-grad when estimating stability). Student processes paired views. Match dense locations by exact pyramid level and anchor/grid index with shared geometry; use clean GT assignment to index supervised foreground pairs. Do not pair unrelated dynamically assigned anchors.
5. Use native detection loss on clean and permitted mildly corrupted views; apply consistency at matched locations with detached task-specific weights. Avoid treating severe evidence removal as confidently labeled augmented data. Analyze whether hard-label corruption supervision conflicts with reliability gating.
6. At inference deploy only student; no masks, teacher or reliability computations.

## 5. Candidate mathematical formulation

All equations are provisional and subject to nearest-method audit and pilot evidence.

### Notation

x=original view, x′=perturbed view, M=feathered ROI mask; teacher t and student s; i=matched foreground location with associated GT; q=4-side DFL distribution, p=vector of sigmoid class probabilities.

### View Generation

x_R = (1-M)⊙x + M⊙T(x); x_C = M⊙x + (1-M)⊙T(x). T is appearance-only. ROI box is not fracture segmentation.

### Reliability Candidate

r_i^b = clip(IoU(b_t(x),g_i),0,1) × clip(IoU(b_t(x),b_t(x′)),0,1); r_i^c = p_t(y_i|x) × [1 - JSD_Bern(p_t(x),p_t(x′))/log(2)]. Use mean Bernoulli JS over classes; detach and clamp [0,1]. No clinical visibility claim. An alternative clean-only gate is required to test whether stability gating merely excludes hard examples.

### Loss

L = L_det(x) + η L_det(x′)_mild + α L_loc + β L_sub. L_loc = Σ_i r_i^b mean_side KL(q_t||q_s)/(ε+Σ_i r_i^b). L_sub = Σ_i r_i^c mean_class KL_Bern(p_t||p_s)/(ε+Σ_i r_i^c). Clean teacher distributions stop-gradient. If no matched locations or zero total weight return differentiable zero. Use float32 for stable probability math.

### Design Caution

Reliability proxy formula is an initial implementation candidate, not a verified contribution. Teacher stability can suppress hard instances and lead to selection bias; compare uniform weights, common task weight, confidence-only and clean-only gates; log effective sample mass, class coverage and weight distribution by perturbation. Choose η,α,β and mask margins on validation under fixed budget; do not optimize against test.

## 6. Implementation and engineering tests

### Data

Custom transform/paired collate preserving identical geometry, ROI masks after letterbox and mosaic if enabled; initially use a controlled no-mosaic diagnostic or keep augmentation matched in every method. Do not change original disk images.

### Trainer

Frozen teacher eval/no_grad; student normal optimizer; explicit forward hooks or version-specific criterion interfaces. Pin Ultralytics and record source SHA; verify native loss and DFL decoding. Teacher has no gradients or optimizer updates.

### Loss

Use matched levels/locations and one GT assignment; Bernoulli KL for independent sigmoid classes, categorical KL for DFL bins. Avoid accidental double sigmoid, mismatched logits or unnormalized distributions.

### Unit Tests

- Identity perturbation yields identical pixels and geometry; masks and protected margins correct.
- Exact grid correspondence; multi-GT/no-GT cases and healthy-only examples safe.
- Equal teacher/student distributions give near-zero consistency; gradients finite under FP32 and AMP.
- Detached weights and teacher; disabled losses recover baseline numerically.
- Checkpoint roundtrip; student parameters/FLOPs unchanged; no inference dependency on teacher/masks.
- Reproducible corruptions and area controls; no test access during development.

## 7. Controlled experiment matrix

| ID | Treatment | Purpose |
| --- | --- | --- |
| ECR-D00 | Clean validation baseline | Establish mAP, recall, subtype errors |
| ECR-D01 | Whole-image corruption | Blur, contrast, noise, resizing severity curves |
| ECR-D02 | Region vs context vs random area masks | Establish differential sensitivity; no training |
| ECR-B00 | Native YOLO11n | Matched baseline |
| ECR-B01 | Conventional corruption augmentation | Equal views and optimizer steps |
| ECR-B02 | Standard teacher–student distillation | Same teacher and student capacities |
| ECR-B03 | Uniform paired consistency | Same spatial perturbations and losses, equal weights |
| ECR-M01 | Region-selective augmentation only | Isolate mask effect |
| ECR-M02 | Shared reliability weight | Isolate generic weighting |
| ECR-M03 | Separate task-specific weights | Test core mechanism |
| ECR-M04 | Complete candidate | Only after preceding comparisons |
| ECR-A01 | Remove loc/sub term, clean-only/confidence-only gate, random masks | Mechanism-specific ablations |
| ECR-R01 | Matched seeds and optional second detector | Reproducibility and transferability |
| ECR-T00 | Frozen publisher test clean and predefined corruptions | Final benchmark only |

## 8. Evaluation metrics

- Clean mAP50/mAP50–95/AP75, per-class and fracture macro AP.
- Mean corrupted AP across predeclared corruption families and severities; report absolute AP and retention = corrupted AP / clean AP when denominator >0.
- Region/context difference with area-matched controls; localization-only one-to-one recall and subtype correctness among matches at fixed thresholds; false positives/image.
- Calibration optional (detection-aware definition); do not use classification ECE without matched detection protocol.
- Same-device batch-1 latency/FPS, parameters/FLOPs, training GPU memory, total teacher+student compute.

## 9. Go/no-go gates

- ECR-G0: original dataset and reference environment verified; no training until protocol freeze.
- ECR-G1: meaningful and reproducible differential error patterns on validation under reasonable corruption; rule out mask artifact/area confounding. If absent, stop/revise.
- ECR-G2: close-method full-text/source comparison distinguishes region/context-conditioned task-specific weighting from existing degradation-aware and contextual consistency. If equivalent, stop/reformulate.
- ECR-G3: synthetic and real train-batch tests pass, equal-budget controls ready.
- ECR-G4: repeated seeds improve predeclared corruption metric over strongest control while meeting clean-performance margin; no inference overhead verified. Margins set before training, no post hoc cherry-picking.
- ECR-G5: frozen method, reporting and publisher test evaluation; synthetic robustness not clinical validation.

## 10. Risks and mitigation

- Synthetic perturbations may not represent actual acquisition noise or MRI physics.
- ROI box contains normal anatomy and does not mark fracture evidence precisely; context may itself be diagnostic.
- Teacher predictions and stability are imperfect proxies; gating may preferentially ignore rare classes.
- Paired views/teacher incur training cost, and comparisons must account for extra forward passes.
- Original test set is small (64 images).

## 11. Potential contributions (conditional)

- A tested region-versus-context sensitivity analysis for lightweight fracture detection.
- A differentiated instance-level task-specific consistency weighting mechanism, only if novelty audit and ablations support it.
- Evidence of robustness/efficiency trade-off under controlled stress tests; no claim of clinical deployment readiness.

## 12. Literature and novelty boundaries

Prior conversation literature references are carried forward as research leads; this document does not constitute a new systematic search or fresh full-text/source-code verification. Proposed mechanisms, equations, thresholds and success criteria are design hypotheses. No experimental outcome or publication acceptance is claimed.

- **L01: [LiteFracNet: An Efficient Feature Interaction Network for Fracture Detection in Medical Images](https://doi.org/10.3390/app16157484)** (Applied Sciences, 2026). Lightweight fracture detector; reference for efficiency, not a prerequisite for either idea.
- **L02: [FDEA-Net: Enhancing X-Ray Fracture Detection via Detail-Boosted and Rotation-Aware Feature Encoding](https://doi.org/10.3390/math14030567)** (Mathematics, 2026). Fracture detail and orientation already investigated; generic detail enhancement is not sufficient novelty.
- **L03: [Robustness Evaluation of YOLO-Based Fracture Detection in Low-Quality Radiographs](https://doi.org/10.1038/s41598-026-68627-y)** (Scientific Reports, 2026). Prior fracture robustness work; verify exact corruptions, controls and conclusions.
- **L04: [Progressive Degradation-Aware Distillation for Robust Indoor Object Detection](https://doi.org/10.1038/s41598-026-63984-0)** (Scientific Reports, 2026). Closest degradation-aware distillation competitor; compare equations, conditioning granularity and supervision.
- **L05: [Effects of Image Degradation on Deep Neural Network Classification of Scaphoid Fracture Radiographs](https://medinform.jmir.org/2026/1/e65596/)** (JMIR Medical Informatics, 2026). Image degradation and fracture classification sensitivity; not equivalent to detection.
- **L06: [Localization Distillation for Dense Object Detection](https://doi.org/10.1109/CVPR52688.2022.00919)** (CVPR, 2022). Localization distribution transfer already established.
- **L07: [Focal and Global Knowledge Distillation for Detectors](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_Focal_and_Global_Knowledge_Distillation_for_Detectors_CVPR_2022_paper.html)** (CVPR, 2022). Foreground/background-aware feature distillation already established.
- **L08: [Uncertainty-Aware Gradient Stabilization for Small Object Detection](https://openaccess.thecvf.com/content/ICCV2025/papers/Sun_Uncertainty-Aware_Gradient_Stabilization_for_Small_Object_Detection_ICCV_2025_paper.pdf)** (ICCV, 2025). Uncertainty-aware localization learning; inspect weighting and gradient effects.
- **L09: [Consistency Beyond Contrast: Enhancing Open-Vocabulary Object Detection Robustness via Contextual Consistency Learning](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Consistency_Beyond_Contrast_Enhancing_Open-Vocabulary_Object_Detection_Robustness_via_Contextual_CVPR_2026_paper.pdf)** (CVPR, 2026). Context-based consistency is established; compare region/context perturbations and task-specific weights.
- **L14: [A Real-Time Human Bone Fracture Detection and Classification from Multi-Modal Images Using Deep Learning Technique](https://doi.org/10.1007/s10489-024-05588-7)** (Applied Intelligence, 2024). Dataset and original detection task; annotation semantics must be confirmed.
- **L15: [Performance, Heterogeneity, and Methodological Quality of YOLO-Based Models for Fracture Detection](https://pubmed.ncbi.nlm.nih.gov/42816682/)** (Systematic review (PubMed record), 2026). Heterogeneous results and methodological quality; contextual rationale.

## 13. Parallel roadmap and selection

Investigate ECR first because robustness is testable using current annotations and no inference overhead; investigate CM semantics/error profile in parallel. Do not train both complete models before gates. Neither is locked as novel or sufficient for SCIE Q2–Q4.

| Wave | Task | Dependency |
| --- | --- | --- |
| Wave 0 | Original split preflight, freeze YOLO11n baseline protocol | Shared |
| Wave 1 | Baseline training + close-method literature matrix + annotation semantics review | Shared / parallel research tasks |
| Wave 2 | Validation-only ECR sensitivity and CM confusion/support diagnostics | Both; no test |
| Wave 3 | Choose candidate based on diagnostic and novelty gates; finalize equations, controls and thresholds | Decision |
| Wave 4 | Implement, unit-test, pilot, then matched full training/ablation | Selected idea |
| Wave 5 | Repeat seeds, efficiency, freeze final model and evaluate publisher test | Selected idea |
| Wave 6 | Optional independent dataset with compatible labels; manuscript and journal eligibility check | Only with approval |

- Prefer the idea with demonstrable baseline failure, credible nearest-method differentiation and feasible equal-budget controls.
- ECR offers broad transferability but extra training cost; CM is HBFMID-specific and lower cost but limited paired labels.
- Do not claim novelty from naming, added losses or combinations alone. Predeclare primary metric and clean/overall performance margins; retain negative results.
- A Q2/Q3/Q4 target is not a guarantee. Verify current official JCR category, SCIE indexing and university rules before submission.

## 14. Outstanding decisions

No new model has been trained or coded for this proposal. Exact source/version, loss weights, corruption settings (ECR), family semantics (CM), seed budget, primary metric, decision margins and final journal are not locked. These choices require evidence and protocol freeze. 
