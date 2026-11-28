# Overall Project Tracker — HBFMID

**Goal:** a literature-verified novel method on HBFMID, implemented and tested on Kaggle, written up for an SCI/SCIE JCR Q2–Q3 journal.
**Last updated:** 2026-11-28

Status key: ✅ done · 🟡 in progress / awaiting review · ⬜ not started · ⛔ blocked

| # | Phase | Status | Main deliverable | Gate to pass |
|---|---|---|---|---|
| 1 | Data understanding, base article, literature, candidate ideas | 🟡 awaiting review | `notes/01`–`04`, `literature/03` | You choose the main idea |
| 2 | Idea lock + focused novelty check (full text of closest works) | ⬜ | `notes/05_NOVELTY_MATRIX.md` | No equivalent method found |
| 3 | Framework design (equations, architecture, loss, experiment matrix, metrics) | ⬜ | `notes/06_FRAMEWORK.md`, diagram | You approve the design |
| 4 | Implementation + unit tests (local CPU checks) | ⬜ | `src/`, `tests/` | Forward/backward, loss and export tests pass |
| 5 | Kaggle preflight + baselines (YOLO11n/s, YOLOv8n) | ⬜ | `notebooks/`, `experiments/` | Baselines reproduce published range (~90% mAP50) |
| 6 | Main experiments, ablations, seeds, external FracAtlas test | ⬜ | Results tables, figures | Predeclared criteria met on validation; test run once |
| 7 | Manuscript writing | ⬜ | `manuscript/` | Complete draft |
| 8 | Journal selection (verified JCR quartile) + submission | ⬜ | Submission package | Submitted |

## Phase 1 sub-tasks

| Task | Status | Output |
|---|---|---|
| 1.1 Folder structure, trackers, repo clone | ✅ | this repo |
| 1.2 Dataset analysis and data report | ✅ | `notes/01_DATA_REPORT.md`, `reports/data_audit/` |
| 1.3 Base article summary and critique | ✅ | `notes/02_BASE_ARTICLE_SUMMARY.md` |
| 1.4 Literature table and gaps | ✅ | `literature/03_LITERATURE_REVIEW_AND_GAPS.md` |
| 1.5 Candidate ideas + recommendation | 🟡 awaiting your choice | `notes/04_CANDIDATE_IDEAS.md` |

## Fixed facts (do not re-derive)

* Publisher split 1,347 / 128 / 64; 10 classes; YOLO labels; 640×640; 1,771 boxes.
* Official publisher split used unchanged (decision 2026-11-28). FracAtlas = external generalization test only.
* Test has 0 Linear and 0 Segmental boxes.
* No modality labels; 202 images are MRI by file name; 55% of Comminuted boxes are in MRI-named images.
* Training platform: Kaggle (repo cloned there); local machine for analysis and code.
* No access to clinicians/radiologists: every clinical choice must be justified from literature and tested with data.
