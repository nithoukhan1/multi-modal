# Decision Log

| Date | Decision | Status | Reason / source |
|---|---|---|---|
| 2026-11-28 | Use the publisher split (1,347/128/64) unchanged; no re-splitting | Adopted (carried over from your earlier plan) | Comparability with all HBFMID papers |
| 2026-11-28 | Work only with the official authors' split; no split-similarity analysis in the project | Adopted (your decision) | Same protocol as the authors and all published HBFMID papers |
| 2026-11-28 | Add FracAtlas as external, test-only, class-agnostic generalization evaluation | Adopted (your decision) | Shows generalization beyond HBFMID |
| 2026-11-28 | Main idea: I1 Morphology-Factorized head (MF-YOLO) | **Locked** (your go-ahead, 09:10) | `notes/04`–`06`, `docs/EXECUTION_PLAN.md` |
| 2026-11-28 | Work in parallel: baselines (B1, B2, B3) run on Kaggle while novelty lock and MF implementation proceed | Adopted (your instruction) | Efficiency; baselines do not depend on MF code |
| 2026-11-28 | FracAtlas on Kaggle at `/kaggle/input/datasets/nithoukhan/fracatlasfigshare` | Recorded | Your message |
| 2026-11-28 | Ultralytics pinned to 8.4.220 for all runs | Adopted | Latest release on 2026-11-28; tested locally (smoke run) |
| 2026-11-28 | Treat HBFMID as mixed-modality (not paired); no "fusion" claims | Adopted | No modality labels or patient pairing in the release |
| 2026-11-28 | No clinicians/radiologists available: justify the morphology grouping from published standards (AO/OTA 2018, AO PCCF 2006) and test it with a random-grouping control and Linear sensitivity runs | Adopted (your constraint) | Your instruction |
| 2026-11-28 | Training on Kaggle (clone repo, Save Version); local machine for analysis/code; push approved | Adopted | Your instructions |

| 2026-11-28 | Novelty gate G2 passed with scoped contribution; add W1 (YOLO9000/WordTree-style) control | Adopted | `literature/NOVELTY_MATRIX.md` |
| 2026-11-28 | τ = 1.0 and λ_a = 0.5 fixed in advance (no tuning) | Proposed in PROTOCOL.md | Saves quota; avoids over-fitting the small validation set |

| 2026-12-01 | Proceed with ECR-Frac (your instruction: proceed if it has higher chances) | Adopted | Only novel-method route with measurable headroom; the robustness findings remain as fallback |
| 2026-12-01 | ECR-Frac teacher = same model on the clean view (gradient stopped), not a separately trained frozen teacher | Adopted (deviation from concept) | Standard in consistency training; no extra weight files on Kaggle |
| 2026-12-01 | ECR-Frac round-1 go rule: ECR-M ≥ ECR-B01 + 0.03 held-out-corruption mAP50-95, > ECR-B03, clean ≥ ECR-B01 − 0.01 | Fixed before running | `experiments/S5_ECR_B01_AND_NOVELTY_REPORT.md` |

| 2026-12-02 | Do A (robustness benchmark) + B (degradation predictor) now; final goal C = new-method article on HBFMID | Adopted (your decision) | You need a new-method article for SCI JCR Q2/Q3 |
| 2026-12-02 | New-method track uses the from-scratch protocol of LiteFracNet (300 epochs, SGD, no pretrained weights) | Adopted | Community comparison protocol; architectural priors matter more; smaller seed spread reported |

| 2026-12-03 | Build FracEvi-YOLO (your approval: "Proceed and stepwise guide me") | Adopted | `notes/13_FRACEVI_YOLO_COMPLETE_PLAN.md` |
| 2026-12-03 | Run the full model at seed 0 first, together with the single-module runs | Adopted | Earliest signal on whether the integrated method has headroom before spending quota on all ablations |
| 2026-12-03 | Fixed settings before screening: strip length k = 11, evidence loss weight 0.5, evidence target width 0.25 × box size; no tuning on validation | Adopted | Avoids over-fitting the 128-image validation set |

| 2026-12-03 | Drop FracEvi-YOLO full model and Module A as built (replacing YOLO11n bottlenecks) after seed 0 | Adopted | Full −5.0 mAP50-95; A −2.5 and 30% slower (`experiments/S9_FRACEVI_BATCH1_REPORT.md`) |
| 2026-12-03 | Batch 2 = seed 1 of B+D, D (paired control for B) and C | Adopted | B+D is the only positive signal; gate needs two seeds |
| 2026-12-03 | Screening metrics of the two crashed runs taken from the per-epoch validation log, no retraining | Adopted | Log values equal the report values on the three complete runs |

| 2026-12-03 | Stop FracEvi-YOLO: no variant passes the two-seed gate | Adopted (pre-registered rule) | `experiments/S10_FRACEVI_BATCH2_VERDICT.md` |

| 2026-12-03 | Build FracEdge-YOLO (your approval: "proceed") | Adopted | `notes/16_FRACEDGE_YOLO_COMPLETE_PLAN.md` |
| 2026-12-03 | Fixed before screening: Alpha-CIoU α = 3, edge range ±8 px in 2-px steps, 5 along-edge points, top-300 refined per image; primary metric mAP50-95 | Adopted | No tuning on the 128-image validation set |

| 2026-12-03 | FracEdge-YOLO version 2: balanced M3 losses (YOLO-style weighting, total localisation weight unchanged) and α ramp 1 → 3; version-1 seed-1 runs dropped | Adopted | Training logs showed 3–5× loss imbalance and slow early training (`experiments/S11_FRACEDGE_E2_REPORT.md`) |
| 2026-12-03 | Add null control EDGE_none (custom code path, all modules off) | Adopted | Checks whether the custom training path itself lowers accuracy |

| 2026-12-04 | YOLO11n reference per seed = mean of the standard run and the control run (EDGE_none) at that seed; fixed before seed-1 results | Adopted | Same-seed runs differ by 1.0 mAP50-95 (`experiments/S12_FRACEDGE_V2_AND_CONTROL_REPORT.md`) |

| 2026-12-04 | Stop FracEdge-YOLO: two-seed gate failed (M34 +0.4, full −0.6 mAP50-95) | Adopted (pre-registered rule) | `experiments/S13_FRACEDGE_GATE_AND_NOISE_REPORT.md` |

| 2026-12-05 | Main result stays on HBFMID's official split (LiteFracNet's protocol, 5 seeds, mAP50 and mAP50-95); generalisation second | Adopted (your instruction) | `notes/19_HBFMID_WEAKNESSES_AND_METHOD_PLAN.md` |
| 2026-12-05 | New method FracPrior-YOLO (Fracture-Prior YOLO): M1 fracture-prior pretraining, M2 subtle-fracture scale path, M3 noise-aware box learning; M2/M3 designed after M1's result | Adopted | `notes/19_HBFMID_WEAKNESSES_AND_METHOD_PLAN.md` |
| 2026-12-05 | Add grouped 5-fold cross-validation over all 1,539 images as additional evidence (folds keep all versions of a source image together) | Adopted (your approval: "yes add 5 fold") | `configs/cv/hbfmid_grouped_5fold.csv` |
| 2026-12-05 | GRAZPEDWRI-DX used for M1 pretraining only (no official split exists; split by patient 95/5, the 5 % only monitors pretraining); FracAtlas stays the zero-shot generalisation test | Adopted | `scripts/prepare_grazpedwri.py` |
| 2026-12-05 | Module rule fixed before running: keep a module only if its mean gain over the previous step is positive in both mAP50 and mAP50-95 in cross-validation, positive in at least 4 of 5 folds, and the official-split mean does not drop | Adopted (pre-registered) | `notes/19_HBFMID_WEAKNESSES_AND_METHOD_PLAN.md` |
| 2026-12-06 | M1 (full transfer of the GRAZPEDWRI-DX pretraining) not kept: mAP50-95 lower in all 3 seeds | Adopted (pre-registered rule) | `experiments/S15_FRACPRIOR_M1_REPORT.md` |
| 2026-12-06 | Next: M1b, same pretraining but the box branch of the detection head re-initialised (box-style mismatch measured: pretrained boxes ~0.54× HBFMID area); same 300-epoch recipe, nothing tuned on validation | Adopted | `configs/FP_M1b_yolo11n_scratch.yaml` |
| 2026-12-06 | M1b (fresh box branch) not kept: mAP50-95 lower in all 3 seeds | Adopted (pre-registered rule) | `experiments/S16_FRACPRIOR_M1B_REPORT.md` |
| 2026-12-06 | Next: M1c, GRAZPEDWRI-DX boxes enlarged ×1.33 width / ×1.19 height (1 / median ratios measured on HBFMID training images only) before pretraining; full transfer; fixed before any M1c result | Adopted | `configs/PRE_grazpedwri_fracture_harmonised_yolo11n.yaml` |
| 2026-12-07 | Screen M2 and M3 now, each alone on top of the baseline YOLO11n, in parallel with M1c (3 seeds each); combine only modules that pass | Adopted (your request: run in parallel) | `notes/20_FRACPRIOR_M2_M3_DESIGN.md` |
| 2026-12-07 | M2 = stride-4 detection level; M3 = Gaussian edge-distribution targets, σ = max(0.05 × box side, 0.5 bin), fixed a priori | Adopted | `notes/20_FRACPRIOR_M2_M3_DESIGN.md` |
| 2026-12-08 | M1c, M2 and M3 not kept: mean mAP50-95 below the baseline for each | Adopted (pre-registered rule) | `experiments/S17_FRACPRIOR_M1C_M2_M3_REPORT.md` |
| 2026-12-08 | Proposed (not yet approved): Stage 1 = re-implement LiteFracNet under our protocol (3 seeds; reproduced if ≥ 92.5 mAP50); confirm ECR-Frac with seeds 3–4 (kept if 5-seed paired gain ≥ +0.8 mAP50 and ≥ +0.5 mAP50-95, mAP50 positive in ≥ 4 of 5 seeds); grouped 5-fold CV of the baseline | Approved by you 2026-12-08 ("Lets try stage 1") | `notes/21_FULL_REVIEW_WHY_METHODS_FAIL_AND_PATH_FORWARD.md` |
| 2026-12-08 | Stage 1 runs as three parallel Kaggle notebooks (A, B, C); the cross-validation uses the COCO-pretrained YOLO11n (`B2_yolo11n_flat`, 200 epochs), the regime of ECR-Frac and of the fracture-prior pretraining; LiteFracNet re-implemented from the paper's equations and Figure 2, with source-block defaults where the paper gives no value | Adopted | `notes/22_STAGE1_PLAN_AND_KAGGLE_GUIDE.md` |

| 2026-12-09 | Stage 1 verdicts: LiteFracNet not reproduced (89.4 < 92.5; becomes the same-protocol comparison row); ECR-Frac confirmed (+1.15 / +1.21, 5 paired seeds) and becomes the core of the integrated method | Adopted (pre-registered rules, notes/22) | `experiments/S18_STAGE1_RESULTS_REPORT.md` |
| 2026-12-09 | Stage 2: ECR-Frac and the fracture-prior start (`FP_M1c_yolo11n_flat`) each tested on the 5 grouped folds against the Stage 1c baseline, notes/19 module rule; fixed before any Stage 2 result | Adopted | `experiments/S18_STAGE1_RESULTS_REPORT.md` section 5 |
| 2026-12-09 | Stage 2: ECR-Frac and the fracture-prior start (`FP_M1c_yolo11n_flat`) both kept (grouped-fold module rule passed, 4 of 5 folds in both metrics); the fracture prior still needs its official-split check | Adopted (pre-registered rule) | `experiments/S19_STAGE2_RESULTS_REPORT.md` |
| 2026-12-09 | Stage 2c: integrated method = ECR-Frac trained from the fracture-prior weights (`ECR_FP_ecr_frac_fprior`); rules 1–4 (fracture prior not lower on the official split; integrated ≥ +0.8 / +0.5 over YOLO11n with 4 of 5 seeds; each component adds; FracAtlas above ECR-Frac alone in 4 of 5 seeds) fixed before any result | Adopted | `experiments/S19_STAGE2_RESULTS_REPORT.md` section 5 |
| 2026-12-10 | Stage 2c: integrated method (ECR-Frac + fracture prior) not kept (rule 2: +0.42 mAP50-95 < +0.5; rule 3: below ECR-Frac alone in mAP50-95, 5/5 seeds). Paper's method = ECR-Frac; fracture-prior start reported as a studied variant (FracAtlas +3.0 AP50, 5/5) | Adopted (pre-registered rules, S19) | `experiments/S20_STAGE2C_RESULTS_REPORT.md` |
| 2026-12-10 | Stage 3: ECR-Frac from scratch, 5 seeds (same protocol as LiteFracNet); ECR-Frac ablation (B01, B03, B04) seeds 3–4 for 5 paired seeds; rules fixed in S20 section 7 before any result | Adopted | `experiments/S20_STAGE2C_RESULTS_REPORT.md` |
| 2026-12-11 | Stage 3 rules 1 and 2 failed: ECR-Frac gives no clean gain from scratch, and its consistency component does not add over corruption augmentation (+0.14 / +0.50, 5 seeds); PDAD-style competitor equal. ECR-Frac cannot be claimed as a method whose components each add | Adopted (pre-registered rules, S20) | `experiments/S21_STAGE3_RESULTS_REPORT.md` |
| 2026-12-11 | Option B (your choice): final pre-registered attempt ECR-D (ECR-Frac + degradation predictor). Kept only if, over 5 paired seeds, it gains ≥ +0.8 / +0.5 over YOLO11n and beats both ECR-Frac and ECR-B04 in both metrics (≥ 4 of 5 seeds in one). If not, no further HBFMID module; direction reconsidered with you | Adopted (your decision: "lets try B") | `notes/26_STAGE4_ECR_D_PLAN_AND_GUIDE.md` |
| 2026-12-11 | ECR-D not kept (rules 2–3 failed: +0.34 / −0.23 vs ECR-Frac, +0.07 / −0.28 vs ECR-B04). No further module for official-split metrics | Adopted (pre-registered rules, notes/26) | `experiments/S22_STAGE4_ECR_D_RESULTS_AND_DIRECTION.md` |

## Open questions

1. Main idea choice (I1 recommended).
2. Pretrained (COCO) initialisation vs scratch for the main track. Recommendation for Phase 3: pretrained, because it is cheaper on Kaggle and what Parvin & Rahman used; scratch only if we compare against LiteFracNet's scratch protocol.
| 2026-12-12 | Equal-budget tuning of YOLO11n and ECR-Frac (image size, optimizer, augmentation), settings chosen on held-out training folds, confirmed with 5 seeds | Proposed, awaiting your decision | `notes/27_TUNING_PLAN_SOTA_GAP_AND_WRIST_DATASET.md` |
| 2026-12-12 | Run the image-size study (YOLO11n and ECR-Frac at 640, 800, 960; 2 tuning folds from the official training images) and include it in the paper as a sensitivity analysis. Larger size adopted only if ≥ +1.0 mAP50-95 on the mean of both folds | Adopted (your decision: "yes we push it") | `notes/28_IMAGE_SIZE_STUDY_PLAN_AND_GUIDE.md` |
| 2026-12-12 | Paper framing: robust, transferable fracture detector that beats YOLO11n, the base paper and several baselines under the same settings | Adopted (agreed with you) | `docs/PROGRESS.md` |
| 2026-12-12 | Baselines at the image size fixed by notes/28, with YOLO11n's settings; RT-DETR-L keeps its own optimizer recipe (AdamW 1e-4) and gets 3 seeds because of cost | Prepared | `notes/29_BASELINE_RUNS_PLAN_AND_GUIDE.md` |
| 2026-12-13 | Main comparison table stays at 640 px for every model; 960 px is confirmed on the official split for both ECR-Frac and YOLO11n with the rules in S23 section 5 before it can become the headline setting | Adopted (pre-set rule of notes/28 plus equal-size comparison) | `experiments/S23_IMAGE_SIZE_STUDY_REPORT.md` |
| 2026-12-13 | 960 px rejected for the paper's main setting (official split: ECR-Frac −1.74 mAP50-95, 0 of 3 seeds); seeds 3–4 not run; 640 against 960 reported as the image-size table | Adopted (pre-set rule, S23 section 5) | `experiments/S24_BASELINES_AND_960_REPORT.md` |
| 2026-12-13 | Claims limited to robustness, transfer and comparable clean accuracy; no claim of the highest mAP50. The control FP_B01 decides whether ECR-Frac is the method | Adopted (results of S24, rule of S22) | `experiments/S24_BASELINES_AND_960_REPORT.md` |
| 2026-12-13 | Paper's method = ECR-Frac trained from the fracture-prior start (ECR-FP); replaces the S20 decision (ECR-Frac alone). Claim over plain augmentation limited to cross-dataset transfer | Adopted (control rule passed, S25) | `experiments/S25_CONTROL_RESULT_AND_METHOD_DECISION.md` |
| 2026-12-13 | One last ablation (FP_B03, uniform consistency from the fracture prior), then models are frozen and the test set is evaluated once with the protocol of S25 section 7 | Proposed | `experiments/S25_CONTROL_RESULT_AND_METHOD_DECISION.md` |
| 2026-12-14 | Region/context conditioning kept as a claimed contribution (full model beats uniform consistency in both rule measures) | Adopted (rule of S25 section 6) | `experiments/S26_ABLATION_REGION_CONTEXT_RESULT.md` |
| 2026-12-14 | Models frozen when the final test notebook is run; no further tuning (optimizer, augmentation) after that | Proposed, takes effect when you run the notebook | `notes/30_FINAL_TEST_GUIDE.md` |
| 2026-12-14 | Experiments closed after the one-time test evaluation; claims fixed as in S27 section 5 (robustness, transfer, comparable clean accuracy; conditioning gain reported as not confirmed on the test set) | Adopted (protocol of S25 and notes/30) | `experiments/S27_FINAL_TEST_RESULTS.md` |
