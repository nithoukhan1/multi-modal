# HBFMID research project (multi-modal fracture detection)

PhD research project on the **Human Bone Fractures Multi-modal Image Dataset (HBFMID)**
(Parvin & Rahman, *Applied Intelligence* 2024; data DOI 10.17632/xwfs6xbk47.1). Target: SCI/SCIE JCR Q2–Q3 journal paper.

## Where things are

| Folder | Contents |
|---|---|
| `docs/` | `PROJECT_TRACKER.md` (overall phases), `PROGRESS.md` (dated log), `DECISION_LOG.md` |
| `notes/` | Phase write-ups: data report, base-article review, candidate ideas |
| `literature/` | Literature inventory (`HBFMID_Literature.json`) and review/gap analysis |
| `scripts/` | Read-only data audit scripts (run locally or on Kaggle) |
| `reports/` | Generated outputs (data audit CSV/JSON/figures) |
| `experiments/` | Experiment configs, run registry and results (Phase 5+) |
| `notebooks/` | Kaggle notebooks (Phase 5+) |
| `manuscript/` | Paper drafts (Phase 7+) |

## Data paths

* Local: `E:\PhD\Admitted\Research\Project 3\HBFMID\Bone Fractures Detection` (this repo sits next to it; data is not committed)
* Kaggle: `/kaggle/input/datasets/nithoukhan2/hbfmid/Human Bone Fractures Multi-modal Image Dataset (HBFMID)/Bone Fractures Detection`
* External generalization test: FracAtlas (`..\FracAtlas (FigShare)\FracAtlas`; Kaggle `/kaggle/input/datasets/nithoukhan/fracatlasfigshare`), test-only

## Run on Kaggle

Open `notebooks/S0_S1_preflight_baseline.ipynb` on Kaggle, add both datasets, GPU T4 x1, Internet ON, set `CONFIG`/`SEED` in cell 1, then **Save Version → Save & Run All**. Send back `<RUN_ID>_report.zip`.

## Reproduce the data audit

```bash
python scripts/data_audit.py --root "<dataset root>" --out reports/data_audit
```
