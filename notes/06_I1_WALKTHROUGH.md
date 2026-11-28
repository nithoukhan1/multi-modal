# 06 — I1 (MF-YOLO) Step-by-Step Walkthrough

**Date:** 2026-11-28 · **Status:** explanation for your review before locking I1
**Companion:** `05_I1_DETAILED_DESIGN.md` (compact design). This document teaches the same idea slowly, with numbers, shapes, code sketches and the run order.
**Ultralytics version read for this walkthrough:** 8.4.14 (the local copy in `Project 3\WT-YOLO26`). Code sketches follow that version; we will pin one version for the whole project.

---

# Part A — The idea and the intuition

## A1. What a normal YOLO detector does with HBFMID's 10 classes

For every location in the image (an "anchor"), YOLO predicts:
* a **box** (where), and
* **10 class scores** (what), each an independent yes/no probability: "is this Comminuted?", "is this Greenstick?", ... "is this Transverse?".

The 10 scores are learned **separately**. A training box of class *Segmental* only teaches the "Segmental" output. With 18 Segmental training boxes and 630 Transverse Displaced boxes, the rare outputs learn from almost nothing.

## A2. What the class names actually tell us

The names are not 10 unrelated things. They answer four questions that the fracture classification literature asks:

| Question | Possible answers | Literature source |
|---|---|---|
| Q1. Is there a fracture here? | yes / no (Healthy) | — |
| Q2. Which group? | simple · multifragmentary · incomplete | AO/OTA 2018 (types A and C); AO paediatric classification (greenstick) |
| Q3. Which pattern in that group? | simple: transverse, oblique, spiral · multifragmentary: comminuted, segmental · incomplete: greenstick, linear | same |
| Q4. Displaced? | yes / not labelled displaced | base paper (Sec. 1, Fig. 1) |

So *"Oblique Displaced"* = fracture + simple + oblique + displaced, and *"Segmental"* = fracture + multifragmentary + segmental.

## A3. The idea in one sentence

**Let the detector answer the four questions separately, then multiply the answers to get the 10 class scores.**

## A4. Why this helps the rare classes (counting the training boxes each answer learns from)

| Output | Learned from (training boxes) | In a normal YOLO head |
|---|---:|---:|
| Q1 fracture-ness | all 1,494 fracture boxes | — (does not exist) |
| Q2 "multifragmentary" | Comminuted 168 + Segmental 18 = **186** | Segmental output learns from 18 |
| Q2 "incomplete" | Greenstick 81 + Linear 21 = **102** | Linear output learns from 21 |
| Q4 displacement | T 120 + TD 630 + O 48 + OD 342 = **1,140** | each of the four outputs learns alone |

A Segmental box still has to be told apart from a Comminuted box (Q3), but the harder parts ("is it a fracture?", "is it multi-fragment?") are learned from many more examples.

---

# Part B — Worked numeric example (one anchor)

Suppose, at one location, the new head outputs these 13 raw numbers (logits):

| Factor | Raw logits | Converted to probability |
|---|---|---|
| fracture-ness `z_f` | 2.0 | σ(2.0) = **0.881** |
| healthy `z_h` | −3.0 | σ(−3.0) = **0.047** |
| group `z_G` (simple, multi, incomplete) | [2.0, 0.0, −1.0] | softmax = **[0.844, 0.114, 0.042]** |
| pattern in simple (transverse, oblique, spiral) | [1.0, 0.2, −0.5] | softmax = **[0.598, 0.269, 0.133]** |
| pattern in multi (comminuted, segmental) | [0.5, −0.5] | softmax = **[0.731, 0.269]** |
| pattern in incomplete (greenstick, linear) | [0.3, −0.3] | softmax = **[0.646, 0.354]** |
| displacement `z_d` | 1.5 | σ(1.5) = **0.818** |

σ = sigmoid, softmax = normalised exponentials (they sum to 1 inside each group).

**Multiply along each class's path:**

| Class | Path | Probability |
|---|---|---:|
| Transverse Displaced | 0.881 × 0.844 × 0.598 × 0.818 | **0.363** |
| Transverse | 0.881 × 0.844 × 0.598 × (1 − 0.818) | 0.081 |
| Oblique Displaced | 0.881 × 0.844 × 0.269 × 0.818 | 0.163 |
| Oblique | 0.881 × 0.844 × 0.269 × 0.182 | 0.036 |
| Spiral | 0.881 × 0.844 × 0.133 | 0.099 |
| Comminuted | 0.881 × 0.114 × 0.731 | 0.074 |
| Segmental | 0.881 × 0.114 × 0.269 | 0.027 |
| Greenstick | 0.881 × 0.042 × 0.646 | 0.024 |
| Linear | 0.881 × 0.042 × 0.354 | 0.013 |
| Healthy | 0.047 | 0.047 |

**Checks that always hold (they are the mathematical guarantees of the design):**
1. The 9 fracture probabilities add up to 0.881 = fracture-ness. So fracture-ness is a true "there is a fracture here, whatever type" score. This is what we use on FracAtlas.
2. Transverse + Transverse Displaced = 0.363 + 0.081 = 0.444 = 0.881 × 0.844 × 0.598. Displacement only splits the "transverse" belief; it never creates or removes it.
3. The final prediction at this anchor is **Transverse Displaced (0.363)**, exactly like a normal YOLO output, so NMS and mAP work unchanged.

**Pseudo-logit (how it plugs into YOLO).** Ultralytics expects logits and applies sigmoid itself. We give it `ℓ = log(p / (1 − p))`. For Transverse Displaced: ℓ = log(0.363 / 0.637) = **−0.561**, and σ(−0.561) = 0.363 again. Everything downstream sees exactly the composed probability.

---

# Part C — How it works inside YOLO (shapes, composition, loss, frequency correction)

## C1. Where it sits in YOLO11n

```
image 640×640
  └─ backbone + neck (unchanged)
       ├─ P3: 80×80 grid   (6,400 anchors, stride 8)
       ├─ P4: 40×40 grid   (1,600 anchors, stride 16)
       └─ P5: 20×20 grid   (  400 anchors, stride 32)   total A = 8,400 anchors
  └─ Detect head, per level:
       ├─ cv2 (box branch)   → 64 channels = 4 sides × 16 DFL bins      (unchanged)
       └─ cv3 (class branch) → 10 channels in YOLO11n
                              → 13 channels in MF-YOLO                    (the only change)
```

The 13 channels are: `z_f (1) | z_h (1) | z_G (3) | z_P simple (3) | z_P multi (2) | z_P incomplete (2) | z_d (1)`.

Tensor shapes for batch size B:

| Tensor | Shape | Notes |
|---|---|---|
| factor logits | (B, 13, 8400) | output of the last 1×1 conv of cv3, concatenated over P3/P4/P5 |
| composed log-probabilities | (B, 10, 8400) | Part B, done with `logsigmoid` / `log_softmax` |
| pseudo-logits `scores` | (B, 10, 8400) | replaces the standard `scores` tensor |
| boxes | (B, 64, 8400) | unchanged |

Extra parameters: the last 1×1 conv grows from 10 to 13 output channels, i.e. +3 × (64 + 1) × 3 levels ≈ **+600 parameters** on 2.6 M (0.02%). FLOPs: negligible.

## C2. The composition, written as code logic

```
log p(TD) = logsigmoid(z_f) + log_softmax(z_G)[simple] + log_softmax(z_P_simple)[transverse] + logsigmoid(z_d)
log p(T)  = ... same ...                                                                  + logsigmoid(−z_d)
log p(Segmental) = logsigmoid(z_f) + log_softmax(z_G)[multi] + log_softmax(z_P_multi)[segmental]
log p(Healthy)   = logsigmoid(z_h)
ℓ(c) = log p(c) − log(1 − p(c)) = log p(c) − log(−expm1(log p(c)))     (clamped for stability)
```

Working in log space avoids multiplying many small numbers (which underflows in FP16 mixed precision on the T4).

## C3. The loss (what the model is trained to do)

**Standard YOLO part (unchanged):** For every image, Ultralytics' *task-aligned assigner* decides which anchors are responsible for which ground-truth box and gives each a soft target `q` between 0 and 1 (higher when the predicted box overlaps the true box well). The classification loss is BCE between σ(ℓ) and those targets, plus CIoU and DFL losses for the box. Because ℓ is a pseudo-logit, **this whole part runs unchanged on the composed scores**.

**MF auxiliary part (new, small):** for anchors assigned to a fracture box, we add direct supervision of the factors:

| Term | Applied to | Target |
|---|---|---|
| `L_group` (cross-entropy on `z_G`) | anchors assigned to any fracture class | the class's group |
| `L_pattern` (cross-entropy on that group's `z_P`) | same | the class's pattern |
| `L_disp` (BCE on `z_d`) | only anchors of T, TD, O, OD | displaced = 1 for TD/OD, 0 for T/O |
| (nothing) | Spiral, Comminuted, Segmental, Greenstick, Linear for `z_d`; Healthy for all factors | masked, no penalty |

Total: `L = L_YOLO(box, cls, dfl) + λ_a · (L_group + L_pattern + L_disp)`, with `λ_a` around 0.5 (tuned on validation; `λ_a = 0` is an ablation).

**Example of gradient flow for one Segmental box:** the standard BCE raises p(Segmental) at its anchors, which pushes up `z_f`, the "multi" entry of `z_G`, and the "segmental" entry of `z_P multi`, and pushes down the others. The "multi" group logit is *also* pushed up by every one of the 168 Comminuted boxes. That shared push is the mechanism.

## C4. The frequency correction (logit adjustment)

Training-set frequencies of the groups: simple 1,206 (80.7%), multi 186 (12.4%), incomplete 102 (6.8%). A model trained on this will prefer "simple" whenever unsure.

**Logit adjustment** (Menon et al., ICLR 2021): during training only, add `τ · log(frequency)` to the group (and pattern) logits:

| | simple | multi | incomplete |
|---|---:|---:|---:|
| log frequency | −0.214 | −2.083 | −2.684 |
| raw logits (example) | 2.0 | 0.0 | −1.0 |
| softmax **during training** (logits + log freq, τ = 1) | 0.976 | 0.020 | 0.004 |
| softmax **at inference** (raw logits) | 0.844 | 0.114 | 0.042 |

During training, the rare groups look "harder", so the network learns to push their raw logits higher than it otherwise would. At inference the correction is removed, so rare groups get a fair chance. Same idea inside each group's patterns (e.g. spiral is 5.5% of "simple"). τ is chosen on validation (τ = 0 is an ablation).

## C5. Initial values (so training starts stable)

* `z_f`, `z_h` biases start so that σ ≈ 0.01 (same rule YOLO uses for class biases: most anchors are background).
* Group / pattern biases start at log(frequency), so the initial guesses match the data.
* `z_d` bias starts at log(972/168) ≈ 1.76, the displaced/not ratio.
* When starting from COCO-pretrained YOLO11n, backbone, neck, box branch and the first two layers of the class branch are copied; only the final 13-channel conv is new.

---

# Part D — The framework (one picture)

```mermaid
flowchart TB
  subgraph Input
    I[HBFMID image<br/>X-ray or MRI, 640x640]
  end
  subgraph Unchanged YOLO11n
    BB[Backbone] --> NK[Neck: P3 80x80, P4 40x40, P5 20x20]
    NK --> BOX[Box branch cv2<br/>64 ch: DFL box]
  end
  I --> BB
  NK --> CLS[MF class branch cv3<br/>13 factor logits]
  subgraph MF factorized scoring
    CLS --> F[fracture-ness s_f]
    CLS --> H[healthy s_h]
    CLS --> G[group: simple / multi / incomplete]
    CLS --> P[pattern within group]
    CLS --> D[displacement]
    F & G & P & D --> C[multiply along the class path<br/>log-space]
    H --> C
    C --> L10[10 class pseudo-logits]
  end
  L10 --> TAL[Task-aligned assigner + BCE<br/>unchanged]
  BOX --> TAL
  G & P & D --> AUX[Masked auxiliary losses<br/>+ logit adjustment, training only]
  L10 --> NMS[NMS -> boxes + 10 classes<br/>mAP as in all HBFMID papers]
  F --> EXT[Class-agnostic fracture score<br/>FracAtlas generalization test]
```

---

# Part E — Implementation, step by step

## E1. Repository layout we will add

```
multi-modal/
  src/mf_yolo/
    taxonomy.py        # the class -> group/pattern/displacement table + priors
    head.py            # MFDetect: subclass of Ultralytics Detect
    loss.py            # MFDetectionLoss: subclass of v8DetectionLoss
    model.py           # build MF model from a pretrained YOLO, head surgery
    trainer.py         # MFTrainer: makes Ultralytics train the MF model
    eval_fracatlas.py  # class-agnostic evaluation on FracAtlas
    train.py           # one entry point: --config --seed --data --project
  configs/             # one YAML per experiment (B2.yaml, M1.yaml, R1.yaml, ...)
  tests/               # pytest unit tests (run locally on CPU and first on Kaggle)
  notebooks/kaggle_train.ipynb
```

## E2. `taxonomy.py` (sketch)

```python
# class ids from data.yaml
NAMES = ['Comminuted','Greenstick','Healthy','Linear','Oblique Displaced','Oblique',
         'Segmental','Spiral','Transverse Displaced','Transverse']
GROUPS = ['simple', 'multi', 'incomplete']
PATTERNS = {'simple': ['transverse', 'oblique', 'spiral'],
            'multi': ['comminuted', 'segmental'],
            'incomplete': ['greenstick', 'linear']}
# class id -> (group, pattern, displaced)   displaced: 1 / 0 / None (undefined, masked)
MAP = {0: ('multi', 'comminuted', None),   6: ('multi', 'segmental', None),
       9: ('simple', 'transverse', 0),     8: ('simple', 'transverse', 1),
       5: ('simple', 'oblique', 0),        4: ('simple', 'oblique', 1),
       7: ('simple', 'spiral', None),
       1: ('incomplete', 'greenstick', None), 3: ('incomplete', 'linear', None)}
HEALTHY = 2
```

Variants for experiments (A2, A3, S1, S2, R1) are just different versions of this table.

## E3. `head.py` — MFDetect (sketch, Ultralytics 8.4)

```python
class MFDetect(Detect):
    def __init__(self, nc=10, reg_max=16, end2end=False, ch=(), tax=None, tau=1.0):
        super().__init__(nc, reg_max, end2end, ch)
        self.tax = tax; self.nf = 13; self.tau = tau
        for seq in self.cv3:                       # swap only the last 1x1 conv: 10 -> 13 channels
            last = seq[-1]; seq[-1] = nn.Conv2d(last.in_channels, self.nf, 1)

    def forward_head(self, x, box_head=None, cls_head=None):
        if box_head is None or cls_head is None:
            return dict()
        bs = x[0].shape[0]
        boxes = torch.cat([box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], -1)
        factors = torch.cat([cls_head[i](x[i]).view(bs, self.nf, -1) for i in range(self.nl)], -1)
        scores = compose(factors.float(), self.tax, adjust=self.tau if self.training else 0.0)
        return dict(boxes=boxes, scores=scores.to(boxes.dtype), feats=x, factors=factors)
```

`compose()` implements Part C2 (log-sigmoid, log-softmax per group, sum along each class path, convert to pseudo-logits). `bias_init()` is overridden as in Part C5.

## E4. `loss.py` — MFDetectionLoss (sketch)

```python
class MFDetectionLoss(v8DetectionLoss):
    def loss(self, preds, batch):
        bs = preds['boxes'].shape[0]
        (fg_mask, gt_idx, *_), loss, _ = self.get_assigned_targets_and_loss(preds, batch)  # standard YOLO loss
        cls_of_anchor = gather_assigned_class(batch, gt_idx, fg_mask)                      # (B, A), -1 = background
        aux = mf_aux_loss(preds['factors'], cls_of_anchor, self.tax)                        # L_group + L_pattern + L_disp
        total = loss.sum() + self.lambda_a * aux
        return total * bs, torch.cat([loss.detach(), aux.detach()[None]])                   # logs 4 losses
```

## E5. `model.py` + `trainer.py` — making Ultralytics train it

1. Load COCO-pretrained `yolo11n.pt`.
2. **Head surgery:** build `MFDetect` with the same input channels, copy all matching weights from the old head (box branch fully, class branch except the last conv), copy the bookkeeping attributes (`f`, `i`, `type`, `stride`), and put it at `model.model[-1]`.
3. Override `DetectionModel.init_criterion` to return `MFDetectionLoss`.
4. `MFTrainer(DetectionTrainer)` overrides `get_model()` to return this model (Ultralytics would otherwise rebuild a standard head from YAML).
5. Train with `YOLO(...).train(trainer=MFTrainer, data=..., epochs=..., seed=...)`.

Validation, NMS, metrics, `best.pt` saving all stay Ultralytics. Reloading `best.pt` requires `src/` on the Python path (true on Kaggle after cloning the repo).

## E6. Unit tests (must pass before any Kaggle training)

| Test | Checks |
|---|---|
| `test_taxonomy` | every fracture class maps to exactly one group/pattern; only 4, 5, 8, 9 have displacement |
| `test_compose_identities` | Σ fracture probs = s_f; p(T)+p(TD) = s_f·π_simple·π_transverse; σ(ℓ) = p |
| `test_numerics` | extreme logits (±50) and FP16 give no NaN/Inf |
| `test_shapes` | factors (B,13,8400), scores (B,10,8400) for 640 input |
| `test_loss_reduces_to_yolo` | λ_a = 0 and τ = 0 → loss path matches the standard YOLO loss |
| `test_gradients` | all 13 channels receive gradient on a batch containing every class |
| `test_train_smoke` | 2 epochs on 32 images, save and reload `best.pt`, run `val()` |
| `test_worked_example` | reproduces the numbers in Part B |

## E7. Kaggle notebook flow (one notebook, one run per saved version)

| Cell | What it does |
|---|---|
| 1. Settings | `RUN_ID`, `CONFIG` (e.g. `configs/M1.yaml`), `SEED`, `EPOCHS`, `GIT_COMMIT` |
| 2. Clone | `git clone https://github.com/nithoukhan1/multi-modal.git` and `git checkout $GIT_COMMIT` |
| 3. Install | `pip install ultralytics==<pinned>` (Internet ON) |
| 4. Data YAML | write `/kaggle/working/hbfmid.yaml` pointing to the Kaggle input folders (dataset never modified) |
| 5. Receipt | Python/PyTorch/CUDA/GPU versions, image/label counts (expect 1,347/128/64) |
| 6. Tests | `pytest tests -q` (stop if anything fails) |
| 7. Train | `python -m mf_yolo.train --config $CONFIG --seed $SEED --project /kaggle/working/runs` |
| 8. Evaluate | validation metrics JSON, per-class AP, confusion matrix; test set only in the final frozen runs |
| 9. Package | zip results (CSV/JSON/plots, no weights) to `/kaggle/working/<RUN_ID>_report.zip`; weights kept as notebook output |

Run it with **Save Version → Save & Run All**, accelerator GPU T4, Internet ON. You then download the report zip and give it to me; I check it and update `experiments/` and the trackers.

FracAtlas will need to be added to Kaggle as a dataset (it is public; a copy on your Kaggle account is simplest). We will do that when we reach the generalization step.

---

# Part F — Experimentation, step by step

## F1. Fixed protocol (frozen before the first comparison)

| Item | Setting |
|---|---|
| Data | official split 1,347 / 128 / 64, unchanged |
| Initialisation | COCO-pretrained YOLO11n (and YOLOv8n / YOLO11s for G1) |
| Training | 640 px, batch 16, 200 epochs, SGD lr0 0.01, default Ultralytics augmentation, same for all models |
| Seeds | 0, 1, 2 |
| Selection | best epoch by validation fitness (fixed rule) |
| Test set | evaluated once per frozen model, at the end |
| Hardware | Kaggle T4, single GPU |

## F2. Run order (with go / no-go gates)

| Stage | Runs | Purpose | Gate to continue |
|---|---|---|---|
| S0 Preflight | environment + data receipt + unit tests + 3-epoch smoke run | everything works on Kaggle | counts match, tests pass, time per epoch measured |
| S1 Baseline | B2 (YOLO11n flat), seed 0 | confirm we reproduce the published range | val mAP50 roughly 88–92% |
| S2 First signal | M1 seed 0, R1 seed 0, H1 seed 0 | does MF help, and is it the clinical grouping? | M1 ≥ B2 on fracture macro mAP50-95 and M1 > R1 on validation |
| S3 Seeds | B2, M1, R1, H1 seeds 1, 2 | stability | paired difference M1 − B2 > 0 on average |
| S4 Long-tail baselines | L1, L2, L3 × 3 seeds | is MF better than standard fixes? | — |
| S5 Ablations | A1–A5, S1, S2 (2–3 seeds) | which parts matter; Linear placement | — |
| S6 Detector-agnostic | G1: MF on YOLOv8n and YOLO11s (+ flat versions) | generality | — |
| S7 Generalization | B2, L3, H1, M1 on FracAtlas | beyond HBFMID | — |
| S8 Final test | all frozen models on the 64 test images, once | official benchmark numbers | — |

If S2 shows no signal, we stop and analyse before spending quota (options in `05`, Part 8).

## F3. Metrics and how each is computed

| Metric | Why |
|---|---|
| mAP50, mAP50-95, precision, recall | standard; comparable with all HBFMID papers |
| fracture-only macro mAP50-95 (9 classes, excludes Healthy) | primary metric for the method |
| group-level AP (simple / multi / incomplete) | shows the mechanism even when rare classes have few val/test boxes |
| within-pair accuracy (T vs TD, O vs OD) | displacement sharing (val support: 79 and 37 boxes) |
| per-class AP + number of boxes | transparency; no claims for classes absent from test |
| FracAtlas class-agnostic AP50; false positives per normal image | generalization |
| params, GFLOPs, latency (T4, batch 1) | cost |

## F4. Statistics

* Every number reported as **mean ± SD over 3 seeds**.
* Main comparisons (M1 vs B2, M1 vs best long-tail baseline, M1 vs R1): **paired difference** per seed with 95% confidence interval.
* On the 64-image test set: **bootstrap** over images (1,000 resamples) for a confidence interval of mAP.
* All runs, including failed or weak ones, are kept in `experiments/` (no cherry-picking).

## F5. What the paper will contain (planned tables and figures)

| # | Table / figure | Content |
|---|---|---|
| T1 | Dataset statistics | classes, boxes per split, box sizes |
| T2 | Morphology mapping | class → group / pattern / displacement, with AO/OTA and PCCF citations |
| T3 | Main results | B1–B3, L1–L3, H1, M1 on validation and test (mean ± SD) |
| T4 | Ablations | A1–A5 |
| T5 | Grouping evidence | M1 vs R1 (random) vs S1/S2 (Linear placement) |
| T6 | Detector-agnostic | MF on YOLOv8n, YOLO11n, YOLO11s |
| T7 | Generalization | FracAtlas AP50 and false positives per normal image |
| T8 | Efficiency | params, GFLOPs, latency |
| T9 | Comparison with literature | Parvin & Rahman, LiteFracNet, others (their reported numbers, labelled as such) |
| F1 | Framework diagram | Part D |
| F2 | Composition diagram | Part B as a figure |
| F3 | Class distribution | from the data report |
| F4 | Confusion matrices | flat vs MF |
| F5 | Per-class AP bars | flat vs MF |
| F6 | Qualitative detections | HBFMID examples, including errors |
| F7 | FracAtlas examples | fracture-ness detections on X-rays |

## F6. Compute plan (estimate; first measured in S0)

About 18 configurations, 2–3 seeds each, ≈ 50 runs. At roughly 1–1.5 T4-hours per 200-epoch YOLO11n run, that is ≈ 50–70 GPU-hours, about 2–3 weeks of Kaggle's weekly GPU quota. Stages S0–S2 (≈ 6 runs) give the go / no-go answer in the first week.

---

# Part G — Summary in five lines

1. **Idea:** answer "fracture? → group → pattern → displaced?" separately and multiply, instead of 10 independent class scores.
2. **Why:** rare classes share learning with common classes that have the same group or attribute; the structure comes from AO/OTA and the AO paediatric classification.
3. **How:** only the last layer of YOLO's class branch changes (10 → 13 outputs); pseudo-logits keep the whole Ultralytics pipeline unchanged.
4. **Proof plan:** strong baselines, a random-grouping control, ablations, 3 seeds, and a FracAtlas generalization test.
5. **Cost:** negligible at inference; ≈ 2–3 weeks of Kaggle GPU quota for all experiments; first answer after ≈ 6 runs.
