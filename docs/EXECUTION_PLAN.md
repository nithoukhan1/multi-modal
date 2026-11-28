# Execution Plan — I1 (MF-YOLO), from idea lock to journal submission

**Date:** 2026-11-28 · **Status:** APPROVED 2026-11-28 (work in parallel). I1 locked.
**Kaggle inputs:** HBFMID `/kaggle/input/datasets/nithoukhan2/hbfmid/Human Bone Fractures Multi-modal Image Dataset (HBFMID)/Bone Fractures Detection`; FracAtlas `/kaggle/input/datasets/nithoukhan/fracatlasfigshare`.
**Parallel start:** baselines B1/B2/B3 run on Kaggle (notebook `notebooks/S0_S1_preflight_baseline.ipynb`) while P2 (novelty) and P4 (implementation) proceed locally.
**Method:** I1, morphology-factorized detection head (`notes/05_I1_DETAILED_DESIGN.md`, `notes/06_I1_WALKTHROUGH.md`).
**Standing rules:** official HBFMID split unchanged; FracAtlas is test-only; no clinicians are available, so every clinical choice is justified from the literature and tested with data; training runs on Kaggle (clone repo → Save Version); push to GitHub after each step; trackers updated at every step.

---

## 0. Who does what

| Role | Responsibilities |
|---|---|
| **Claude** (on your computer) | Literature reading, design documents, all code and unit tests, Kaggle notebooks, checking every Kaggle report, analysis, tables, figures, manuscript drafts, trackers, GitHub pushes |
| **You** | Approve each gate; run Kaggle notebooks (Save Version → Save & Run All) and send back the report zip; create Kaggle datasets (FracAtlas, optional GRAZPEDWRI-DX); final reading of the manuscript; journal account and submission |

A **gate** is a check at the end of a phase. If it fails, we stop and decide together before spending more GPU time.

---

## 1. Timeline overview (estimate)

| Week | Phase | Main output | Your action |
|---|---|---|---|
| 1 | **P2** Novelty lock + **P3** protocol freeze | `NOVELTY_MATRIX.md`, `PROTOCOL.md` | Approve idea lock and protocol |
| 1–2 | **P4** Implementation + unit tests | `src/mf_yolo/`, `tests/`, configs | Upload FracAtlas to Kaggle |
| 2 | **P5** Kaggle S0–S2 (≈ 6 runs) | Baseline + first MF signal | Run 6 notebooks; send zips |
| 2 | **Gate G5** go / no-go | Decision note | Decide with me |
| 3–5 | **P6** Main experiments S3–S7 (≈ 45 runs) | All validation results, FracAtlas | Run notebooks in batches |
| 5–6 | **P7** Final test (S8) + analysis | All tables and figures | Run final evaluation notebook |
| 6–9 | **P8** Manuscript | Full draft | Read and comment |
| 9–10 | **P9** Journal selection + submission | Submission package | Submit |

Total ≈ **10 weeks**. The limiting factor is Kaggle GPU quota (assumed about 30 GPU-hours per week; Kaggle shows your exact quota). Run time per run is measured in S0 and the timeline is updated then.

---

## 2. Phase P2 — Novelty lock (Week 1, Claude, ≈ 2 days)

**Goal:** prove no published method already does what MF-YOLO does.

| Step | Action | Output |
|---|---|---|
| 2.1 | Read in full: hYOLO (arXiv 2510.23278), Krause et al. 2025 (arXiv 2512.14196), SCFAST-YOLO (Front. Med. 2025), Pate et al. 2025 (arXiv 2504.10889), YOLO9000 WordTree (CVPR 2017), hierarchical YOLOv9 on HBFMID (ICDSBS 2025, abstract if paywalled) | reading notes in `literature/` |
| 2.2 | Targeted searches: "factorized classification head detection", "attribute decomposition long-tail detection", "fracture morphology attribute detection", "hierarchical softmax YOLO medical", new HBFMID papers since 2026-11-27 | search log |
| 2.3 | Build a mechanism-level comparison: task, data, where the structure sits, single vs two stage, factor product vs tree, long-tail handling, displacement attribute, external test | `literature/NOVELTY_MATRIX.md` |
| 2.4 | Write the three contribution statements for the paper | in `NOVELTY_MATRIX.md` |

**Gate G2:** no paper combines (a) a single-stage dense detector, (b) a clinically defined factor product with a cross-cutting displacement attribute, (c) long-tail correction, (d) fracture subtypes. If one exists, we change the design or fall back to I4/I5 (decided with you).

## 3. Phase P3 — Protocol freeze (Week 1, Claude, ≈ 1 day)

| Step | Action | Output |
|---|---|---|
| 3.1 | Freeze training settings (pretrained YOLO11n, 640, batch 16, 200 epochs, SGD lr0 0.01, default augmentation, seeds 0/1/2, one pinned Ultralytics version) | `experiments/PROTOCOL.md` |
| 3.2 | Freeze metrics: primary = fracture-only macro mAP50-95 (validation); secondary = mAP50, mAP50-95, group AP, within-pair accuracy, per-class AP, FracAtlas AP50 and false positives per normal image, params/GFLOPs/latency | `PROTOCOL.md` |
| 3.3 | Freeze success criteria and margins (see §9) | `PROTOCOL.md` |
| 3.4 | Experiment registry with every planned run ID, config, seed, status | `experiments/REGISTRY.csv` |
| 3.5 | Freeze the morphology mapping table with citations (AO/OTA 2018, AO PCCF 2006, base paper) | `configs/taxonomy_*.yaml` |

**Gate G3:** you approve `PROTOCOL.md`. After this, settings only change through a logged deviation.

## 4. Phase P4 — Implementation and tests (Weeks 1–2, Claude, ≈ 4 days)

| Step | Action | Output |
|---|---|---|
| 4.1 | `taxonomy.py` + variant tables (full, no-group, no-displacement, Linear-own-group, Linear-in-simple, random grouping with fixed seed) | `src/mf_yolo/taxonomy.py` |
| 4.2 | `MFDetect` head (13 factor channels, log-space composition, pseudo-logits, bias init) | `src/mf_yolo/head.py` |
| 4.3 | `MFDetectionLoss` (masked group / pattern / displacement losses, logit adjustment) | `src/mf_yolo/loss.py` |
| 4.4 | Head surgery from COCO-pretrained YOLO11n / YOLOv8n / YOLO11s; `MFTrainer` | `src/mf_yolo/model.py`, `trainer.py` |
| 4.5 | Long-tail baselines: class-weighted BCE (L1), focal BCE (L2), flat logit adjustment (L3); hierarchy control: flat + auxiliary group head (H1) | `src/mf_yolo/baselines.py` |
| 4.6 | Single entry point `train.py --config --seed --data --project` + one YAML per experiment | `src/mf_yolo/train.py`, `configs/*.yaml` |
| 4.7 | FracAtlas evaluator (class-agnostic AP50 on fractured images; false positives per normal image at a threshold chosen on HBFMID validation) | `src/mf_yolo/eval_fracatlas.py` |
| 4.8 | Unit tests (8 tests listed in `06`, Part E6) + 2-epoch CPU smoke test on 32 images locally | `tests/`, local test log |
| 4.9 | Kaggle notebook template (settings → clone → install → data YAML → receipt → tests → train → evaluate → zip) | `notebooks/kaggle_train.ipynb` |
| 4.10 | Push everything; record the commit hash used for all runs | GitHub |

**FracAtlas on Kaggle:** done (`nithoukhan/fracatlasfigshare`).

**Gate G4:** all unit tests pass locally; the smoke test trains, saves, reloads and validates.

## 5. Phase P5 — First Kaggle runs S0–S2 (Week 2)

| Stage | Runs | Done by | Purpose |
|---|---|---|---|
| S0 | Preflight notebook: environment receipt, counts 1,347/128/64, tests on GPU, 3-epoch smoke run, **seconds per epoch** | You run, I check | Everything works on Kaggle; measure real cost |
| S1 | B2: YOLO11n flat, seed 0, 200 epochs | You run, I check | Baseline in the expected range |
| S2 | M1 (MF full), R1 (random grouping), H1 (flat + aux group head), seed 0 each | You run, I check | First evidence |

After each run: you send `<RUN_ID>_report.zip`; I verify the receipt (commit, config, seed, counts), copy the metrics to `experiments/results/`, update `REGISTRY.csv` and the trackers, and push.

**Gate G5 (go / no-go):**
* B2 validation mAP50 is in a plausible range (roughly 88–92%). If not, fix the setup before anything else.
* **Go** if M1 ≥ B2 on fracture macro mAP50-95 and M1 > R1 on validation (seed 0).
* **Weak signal** (M1 ≈ B2): run seeds 1–2 for B2/M1 only, then decide.
* **No-go** (M1 clearly below B2 and R1): stop, analyse (loss weights, τ, initialisation), one tuning round on validation only; if still negative, fall back (§10).

## 6. Phase P6 — Main experiments S3–S7 (Weeks 3–5)

Runs in priority order, so the most important results arrive first:

| Order | Stage | Configs | Seeds | Runs |
|---|---|---|---|---:|
| 1 | S3 Seeds | B2, M1, R1, H1 | 1, 2 | 8 |
| 2 | S4 Long-tail baselines | L1, L2, L3 | 0, 1, 2 | 9 |
| 3 | S5 Ablations | A1 no fracture-ness, A2 no group level, A3 no displacement, A4 τ = 0, A5 λ_a = 0 | 0, 1 (2 if close) | 10–15 |
| 4 | S5 Mapping sensitivity | S1 Linear own group, S2 Linear in simple | 0, 1 | 4 |
| 5 | S6 Cross-detector | flat + MF on YOLOv8n and YOLO11s (+ B1 YOLOv8n, B3 YOLO11s) | 0, 1, 2 | 12 |
| 6 | S7 Generalization | FracAtlas evaluation of B2, L3, H1, M1 (all seeds) — inference only | — | ≈ 1 notebook |
| opt. | S7b | GRAZPEDWRI-DX "fracture" class, zero-shot, same models — only if quota allows | — | ≈ 1 notebook |

**Robustness evidence the paper will have:** 3 seeds (training randomness), 3 detectors (architecture), random-grouping and sensitivity controls (structure), FracAtlas zero-shot (new data, X-ray only, different hospital), optionally GRAZPEDWRI-DX (paediatric wrist).

**How we work in batches:** I prepare the configs for one stage at a time; you can start several Kaggle notebooks in a week as quota allows (one run per notebook version). Each report is checked before the next stage is released.

**Gate G6:** all planned validation runs complete and verified; results freeze. No further changes to models after this.

## 7. Phase P7 — Final test and analysis (Weeks 5–6)

| Step | Action | Who |
|---|---|---|
| 7.1 | One evaluation notebook: every frozen `best.pt` on the 64-image official test set, once | You run, I prepare and check |
| 7.2 | Statistics: mean ± SD over seeds; paired differences with 95% CI; image-level bootstrap on test | Claude |
| 7.3 | Analyses: confusion matrices (flat vs MF), within-pair errors, group AP, per-class AP with support, MRI-named vs other images, efficiency (params, GFLOPs, T4 latency) | Claude |
| 7.4 | Figures F1–F7 and tables T1–T9 (list in `06`, Part F5), publication quality (300 dpi, consistent style) | Claude |
| 7.5 | Qualitative examples: correct and wrong detections on HBFMID; FracAtlas detections | Claude |

**Gate G7:** results meet the success criteria in §9, or we agree on the honest framing of what was found.

## 8. Phase P8 — Manuscript (Weeks 6–9)

| Step | Section | Content |
|---|---|---|
| 8.1 | Target journal chosen first (§11) | Format, word limit, reference style |
| 8.2 | Methods | Taxonomy with citations, head, composition, loss, logit adjustment, implementation |
| 8.3 | Experimental setup | Dataset, official split, protocol, metrics, statistics, FracAtlas |
| 8.4 | Results | Main comparison, ablations, grouping evidence, cross-detector, generalization, efficiency |
| 8.5 | Introduction + related work | Problem, gap (G1–G7), contributions; HBFMID literature table |
| 8.6 | Discussion + limitations | Label-derived attributes justified by literature only (no expert review), small test set, mixed modality without labels, no clinical validation |
| 8.7 | Abstract, title, highlights, graphical abstract | Per journal |
| 8.8 | Reproducibility | Code on GitHub (tagged release), configs, seeds, data availability statements (HBFMID CC BY 4.0, FracAtlas CC BY 4.0) |
| 8.9 | Internal review pass | Claude checks every number against `experiments/results/`; you read the full draft |

## 9. Success criteria (to freeze in P3)

1. **Primary:** M1 > B2 on validation fracture macro mAP50-95, mean over 3 seeds, paired 95% CI above 0.
2. **Mechanism:** M1 > R1 (random grouping) → the literature-based structure matters.
3. **Competitive:** M1 ≥ the best of L1–L3 and H1 on the primary metric.
4. **No harm:** overall mAP50 not lower than B2 by more than 0.5 points.
5. **Generalization:** on FracAtlas, M1's fracture-ness score gives ≥ B2's class-agnostic AP50 or fewer false positives per normal image.
6. **Generality:** MF improves over flat on at least 2 of the 3 detectors.

Criteria 1–2 are required for the planned paper; 3–6 strengthen it.

## 10. Risks and fallbacks

| Risk | Early sign | Fallback |
|---|---|---|
| A paper with the same mechanism appears | G2 | Narrow the contribution (fracture-specific taxonomy + external test) or switch to I4/I5 |
| No gain over baseline | G5 | One validation-only tuning round (τ, λ_a, init); then reframe as an analysis paper or combine with I2 (modality diagnostics) |
| Gain only on some seeds (noisy) | S3 | Add seeds 3–4 for B2 and M1; rely on paired statistics and group-level AP |
| Random grouping performs as well | S2/S3 | Report honestly; contribution becomes "shared factors for long-tail", weaker but publishable at Q4 |
| Kaggle quota or session limits | S0 timing | Drop optional runs (S7b, 3rd seed of ablations); cut epochs to the point where validation plateaus (decided in S1) |
| Ultralytics version change breaks code | S0 | Version pinned; tests run first in every notebook |
| Reviewer: "labels not validated by experts" | Review | Literature-based mapping, R1 and S1/S2 controls, explicit limitation |
| Small test set (64 images) | Always | Validation-based conclusions, bootstrap CIs, group-level metrics, FracAtlas |

## 11. Journal targets (verify current JCR quartile before choosing)

Quartiles change every June with the new JCR release, and a journal can be in different quartiles in different categories. Before P8 we check the current Web of Science record and your university's rules.

| Priority | Candidate journals (SCIE) | Fit |
|---|---|---|
| Main | *Diagnostics* (MDPI), *Journal of Imaging Informatics in Medicine* (Springer), *Applied Sciences* (MDPI) | Medical imaging AI; LiteFracNet appeared in *Applied Sciences* |
| Alternates | *Signal, Image and Video Processing* (Springer), *Journal of Real-Time Image Processing* (Springer), *BMC Medical Imaging*, *Bioengineering* (MDPI), *IET Image Processing* | Detection methods, efficiency, medical imaging |
| Stretch (if results are strong) | *Applied Intelligence* (base paper venue), *Biomedical Signal Processing and Control* | Higher bar; needs criteria 1–6 met |

## 12. Phase P9 — Submission (Weeks 9–10)

| Step | Action | Who |
|---|---|---|
| 9.1 | Format to journal template; reference style; figure files | Claude |
| 9.2 | Cover letter, highlights, graphical abstract, data/code availability, declarations | Claude drafts, you edit |
| 9.3 | GitHub release tag for the paper version | Claude (with your OK) |
| 9.4 | Plagiarism / similarity self-check of the text | You (journal or university tool) |
| 9.5 | Submission on the journal system | You |
| 9.6 | After review: response letter and revisions | Claude drafts, you submit |

## 13. Documentation kept up to date at every step

| File | Updated when |
|---|---|
| `docs/PROJECT_TRACKER.md` | each phase/gate changes status |
| `docs/PROGRESS.md` | every working session |
| `docs/DECISION_LOG.md` | every decision or deviation |
| `experiments/REGISTRY.csv` | every run planned / run / verified |
| `experiments/results/` | every verified Kaggle report (metrics only, no weights) |

## 14. What I need from you to start

1. **Approve this plan** (or tell me what to change).
2. Confirm that I may **lock I1** and start P2 + P3 (literature and protocol only; no training until G3).
3. Tell me your **Kaggle GPU quota** if you know it (Kaggle → Settings), so I can firm up the timeline.
