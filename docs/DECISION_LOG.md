# Decision Log

| Date | Decision | Status | Reason / source |
|---|---|---|---|
| 2026-11-28 | Use the publisher split (1,347/128/64) unchanged; no re-splitting | Adopted (carried over from your earlier plan) | Comparability with all HBFMID papers |
| 2026-11-28 | Work only with the official authors' split; no split-similarity analysis in the project | Adopted (your decision) | Same protocol as the authors and all published HBFMID papers |
| 2026-11-28 | Add FracAtlas as external, test-only, class-agnostic generalization evaluation | Adopted (your decision) | Shows generalization beyond HBFMID |
| 2026-11-28 | Main idea: I1 Morphology-Factorized head (MF-YOLO) | Proposed, awaiting your choice | `notes/04_CANDIDATE_IDEAS.md` |
| 2026-11-28 | Treat HBFMID as mixed-modality (not paired); no "fusion" claims | Adopted | No modality labels or patient pairing in the release |
| 2026-11-28 | No clinicians/radiologists available: justify the morphology grouping from published standards (AO/OTA 2018, AO PCCF 2006) and test it with a random-grouping control and Linear sensitivity runs | Adopted (your constraint) | Your instruction |
| 2026-11-28 | Training on Kaggle (clone repo, Save Version); local machine for analysis/code; push approved | Adopted | Your instructions |

## Open questions

1. Main idea choice (I1 recommended).
2. Pretrained (COCO) initialisation vs scratch for the main track. Recommendation for Phase 3: pretrained, because it is cheaper on Kaggle and what Parvin & Rahman used; scratch only if we compare against LiteFracNet's scratch protocol.
