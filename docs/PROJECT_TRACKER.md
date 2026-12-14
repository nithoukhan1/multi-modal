# Overall Project Tracker — HBFMID

**All short codes (B2, M1, H1, W1, D00, Gate G1, L04, …) are explained with full names in [`docs/GLOSSARY.md`](GLOSSARY.md).**

**Goal:** a literature-verified novel method on HBFMID, implemented and tested on Kaggle, written up for an SCI/SCIE JCR Q2–Q3 journal.
**Last updated:** 2026-12-14

Status key: ✅ done · 🟡 in progress / awaiting review · ⬜ not started · ⛔ blocked

Detailed steps, owners, gates and timeline: `docs/EXECUTION_PLAN.md` (draft, awaiting approval).

| # | Phase | Status | Main deliverable | Gate | Est. week |
|---|---|---|---|---|---|
| 1 | Data, base article, literature, candidate ideas | ✅ | `notes/01`–`06`, `literature/03` | Idea chosen | done |
| 2 | Novelty lock (full text of closest works) | ✅ G2 passed (scoped contribution; YOLO9000 closest) | `literature/NOVELTY_MATRIX.md` | G2 no equivalent method | 1 |
| 3 | Protocol freeze (settings, metrics, success criteria, registry) | 🟡 draft `experiments/PROTOCOL.md`, awaiting your approval | `experiments/PROTOCOL.md`, `REGISTRY.csv` | G3 you approve | 1 |
| 4 | Implementation + unit tests | ✅ 33/33 tests pass; GPU smoke run passes; 19 configs | `src/mf_yolo/`, `tests/`, `configs/`, notebook | G4 tests + smoke pass | 1–2 |
| 5 | MF-YOLO (morphology-factorized head) experiments | ⛔ STOPPED 2026-11-30: no gain at 100/50/25% data (`experiments/S4_LOWDATA_AND_ECR_G1_REPORT.md`) | negative result on record | — | done |
| 5b | ECR-Frac (evidence-conditioned region/context consistency) | ⛔ STOPPED 2026-12-02: no gain over ECR-B01 corruption augmentation (`experiments/S6_ECR_ROUND1_REPORT.md`) | negative result on record | — | done |
| 5c | A + B robustness benchmark paper | 🟡 all runs and robustness evaluations complete (3 seeds each); next: final test-set evaluation and writing | `experiments/S7_…`, `S8_…` | — | — |
| 5d | C new-method track (from-scratch protocol) | 🔴 FracEdge-YOLO stopped (two-seed gate failed). Key finding: identical YOLO11n runs vary by 2.9 mAP50-95 on HBFMID validation (sd 0.012); +1-point gains need ~24 seeds. Proposed re-target: cross-dataset generalisation (HBFMID → FracAtlas), awaiting your decision | `notes/13_FRACEVI_YOLO_COMPLETE_PLAN.md`, `experiments/S9_FRACEVI_BATCH1_REPORT.md`, `experiments/S10_FRACEVI_BATCH2_VERDICT.md`, `notes/15_FRACEDGE_YOLO_DESIGN.md`, `notes/16_FRACEDGE_YOLO_COMPLETE_PLAN.md`, `experiments/S11_FRACEDGE_E2_REPORT.md`, `experiments/S12_FRACEDGE_V2_AND_CONTROL_REPORT.md`, `experiments/S13_FRACEDGE_GATE_AND_NOISE_REPORT.md` | E3 gate: full model ≥ +1.0 mAP50-95 two-seed mean vs YOLO11n, mAP50 not lower by > 0.5 | — |
| 5e | FracPrior-YOLO (Fracture-Prior YOLO): M1/M1b/M1c fracture-prior pretraining, M2 subtle-fracture scale path, M3 noise-aware box learning | 🔴 all screened, none kept on HBFMID (best: M1c +0.2 mAP50 / −1.4 mAP50-95); robust gain only in generalisation (FracAtlas AP50 ×2–2.8). Direction decision pending with you | `experiments/S15_…`, `S16_…`, `S17_FRACPRIOR_M1C_M2_M3_REPORT.md`, `notes/19`, `notes/20` | each module: + in both metrics | — |
| 5f | Full review and path forward (why methods fail; recommended Stage 1: LiteFracNet re-implementation, ECR-Frac confirmation, grouped 5-fold CV of the baseline) | ✅ Stage 1 done 2026-12-09 (S18): LiteFracNet not reproduced (89.4 / 50.4); ECR-Frac confirmed (+1.15 mAP50 / +1.21 mAP50-95, 5 paired seeds); CV baseline done. ✅ Stage 2 done 2026-12-09 (S19): ECR-Frac and the fracture-prior start both pass the grouped-fold module rule. ✅ Stage 2c done 2026-12-10 (S20): integrated method fails rules 2–3, so the method is ECR-Frac alone; fracture prior = studied variant (FracAtlas +3.0). ✅ Stage 3 done 2026-12-11 (S21): ECR-Frac fails both Stage 3 rules (no gain from scratch; net gain over corruption augmentation +0.14 / +0.50; PDAD-style competitor equal). ✅ Stage 4 done 2026-12-11 (S22): ECR-D passes rule 1 (+1.50 / +0.98) but not rules 2–3, so not kept. 🔴 Direction: your decision (recommended: robustness-and-transfer method paper, ECR-Frac + fracture prior) | `notes/21_FULL_REVIEW_WHY_METHODS_FAIL_AND_PATH_FORWARD.md`, `notes/22_STAGE1_PLAN_AND_KAGGLE_GUIDE.md`, `experiments/S18_STAGE1_RESULTS_REPORT.md`, `experiments/S19_STAGE2_RESULTS_REPORT.md`, `notes/24_STAGE2C_KAGGLE_GUIDE.md`, `experiments/S20_STAGE2C_RESULTS_REPORT.md`, `notes/25_STAGE3_KAGGLE_GUIDE.md`, `experiments/S21_STAGE3_RESULTS_REPORT.md`, `notes/26_STAGE4_ECR_D_PLAN_AND_GUIDE.md`, `experiments/S22_STAGE4_ECR_D_RESULTS_AND_DIRECTION.md` | Stage 1 rules fixed in notes/21 Part 6 | — |
| 5g | Image-size study 640 / 800 / 960 (YOLO11n and ECR-Frac) | ✅ done 2026-12-13: 960 failed on the official split (S24); 640 px fixed for the paper | `experiments/S23_…`, `S24_BASELINES_AND_960_REPORT.md` | — | done |
| 5h | Baselines for the comparison table: YOLOv8n, YOLOv10n, YOLO12n (5 seeds), RT-DETR-L (3 seeds) | ✅ done 2026-12-13 (S24) | `experiments/S24_BASELINES_AND_960_REPORT.md` | all seeds verified | done |
| 5i | Control: fracture-prior start + plain corruption augmentation (FP_B01), 5 seeds | ✅ passed 2026-12-13: full model +0.55 mAP50-95, +1.91 FracAtlas AP50 (S25). **Method fixed: ECR-Frac + fracture-prior start (ECR-FP)** | `experiments/S25_CONTROL_RESULT_AND_METHOD_DECISION.md` | — | done |
| 5j | Last ablation: fracture-prior start + uniform consistency (FP_B03), 5 seeds | ✅ passed 2026-12-14: full model +0.54 mAP50-95 (5 of 5), +1.81 FracAtlas AP50 (4 of 5) | `experiments/S26_ABLATION_REGION_CONTEXT_RESULT.md` | region/context conditioning claimed | done |
| 6 | Main experiments S3–S7 (seeds, long-tail baselines, ablations, cross-detector, FracAtlas) | ⬜ | validation results | G6 results frozen | 3–5 |
| 7 | Final one-time test-set evaluation + analysis, tables, figures | 🟡 test done 2026-12-14 (S27), robustness claim confirmed; figures to be made with the manuscript | `experiments/S27_FINAL_TEST_RESULTS.md` | models frozen | 1 |
| 8 | Manuscript | 🟡 starting: Methods and Results first; target journal to be chosen with you | full draft | your approval | 2–3 |
| 9 | Journal selection (verified JCR) + submission | ⬜ | submission package | submitted | 9–10 |

## Phase 1 sub-tasks

| Task | Status | Output |
|---|---|---|
| 1.1 Folder structure, trackers, repo clone | ✅ | this repo |
| 1.2 Dataset analysis and data report | ✅ | `notes/01_DATA_REPORT.md`, `reports/data_audit/` |
| 1.3 Base article summary and critique | ✅ | `notes/02_BASE_ARTICLE_SUMMARY.md` |
| 1.4 Literature table and gaps | ✅ | `literature/03_LITERATURE_REVIEW_AND_GAPS.md` |
| 1.5 Candidate ideas + recommendation | ✅ I1 recommended; detailed in `05`, `06` | `notes/04`–`06` |

## Fixed facts (do not re-derive)

* Publisher split 1,347 / 128 / 64; 10 classes; YOLO labels; 640×640; 1,771 boxes.
* Official publisher split used unchanged (decision 2026-11-28) for the main result; grouped 5-fold CV over all 1,539 images added as extra evidence (2026-12-05). FracAtlas = external generalization test only. GRAZPEDWRI-DX = M1 pretraining data only.
* Test has 0 Linear and 0 Segmental boxes.
* No modality labels; 202 images are MRI by file name; 55% of Comminuted boxes are in MRI-named images.
* Training platform: Kaggle (repo cloned there); local machine for analysis and code. Ultralytics pinned 8.4.220.
* Kaggle inputs: HBFMID `/kaggle/input/datasets/nithoukhan2/hbfmid/...`; FracAtlas `/kaggle/input/datasets/nithoukhan/fracatlasfigshare`.
* No access to clinicians/radiologists: every clinical choice must be justified from literature and tested with data.
