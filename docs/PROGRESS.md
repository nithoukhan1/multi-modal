# Progress Log

Newest first. One entry per working session.

## 2026-12-14 (evening) — Final test done; experiments closed; writing starts

* One-time test evaluation of 51 frozen models (commit 45f5c83). Report: `experiments/S27_FINAL_TEST_RESULTS.md`.
* Confirmed: full model beats all five standard detectors on degraded images in every seed (+13 to +16 on seen types, +4 to +6.5 on unseen types). Clean accuracy comparable (91.32 / 48.67; RT-DETR-L 92.37 / 49.51, YOLOv8n 91.83 / 49.10).
* Not confirmed on 64 images: the extra gain of the region/context conditioning (+1.11 mAP50-95, 3 of 5 seeds, not significant).
* Next: choose the target journal, then write Methods and Results first.

## 2026-12-14 — Last ablation passed; final test evaluation ready

* FP_B03 (fracture-prior start + uniform consistency), 5 runs verified (commit ce9b979). Full model minus ablation: +0.54 mAP50-95 (5 of 5 seeds, p = 0.012), +1.81 FracAtlas AP50 (4 of 5, p = 0.179). Rule passed: the region/context conditioning is claimed as a contribution. Report: `experiments/S26_ABLATION_REGION_CONTEXT_RESULT.md`.
* One-time test-set evaluation built (`notebooks/final_test.ipynb`, guide `notes/30`), rehearsed on validation images only. The test set is still closed.
* All 51 checkpoints packed in one local file (`results/final_test_weights.zip`, not in git); the notebook now needs two inputs only.
* Next: run the final test (about 1 to 2 GPU-hours), then writing.

## 2026-12-13 (night) — Control passed: the full model is the paper's method

* Control FP_B01 (fracture-prior start + plain corruption augmentation), 5 runs verified (commit 0ed8687). Full model minus control: +0.55 mAP50-95 (4 of 5 seeds, not significant), +1.91 FracAtlas AP50 (5 of 5, p = 0.005). Rule passed. Report: `experiments/S25_CONTROL_RESULT_AND_METHOD_DECISION.md`.
* Claim: ECR-Frac adds transfer over plain augmentation. It does not add robustness over plain augmentation.
* Next: last ablation FP_B03 (fracture-prior start + uniform consistency), 5 seeds, about 6.5 h. Then the one-time test-set evaluation (protocol fixed in S25 section 7), then writing.

## 2026-12-13 (evening) — All baselines complete; 960 px rejected; one control left

* 24 runs verified (commit f701d1d). Report: `experiments/S24_BASELINES_AND_960_REPORT.md`.
* 960 px failed its rule (ECR-Frac −1.74 mAP50-95, 0 of 3 seeds). All results stay at 640 px.
* Clean accuracy: our models are level with the best baselines; YOLO12n (92.27) and YOLOv8n (92.09) have higher mean mAP50. ECR-Frac has the highest mAP50-95 among the compared baselines (51.61).
* Robustness: ahead of all five baselines in every seed. FracAtlas: full model +3 to +4 over small YOLO models, level with RT-DETR-L (12 times larger).
* Next: control `FP_B01` (fracture-prior start + plain corruption augmentation), 5 seeds, about 4 h. It decides whether ECR-Frac can be claimed as the method.

## 2026-12-13 — Image-size study: 960 is a candidate for ECR-Frac, to be confirmed

* 12 runs verified (commit a43f95e). By the pre-set rule ECR-Frac passes at 960 and YOLO11n stays at 640 (narrow miss). The evidence is weak: the folds disagree, and smaller fractures did not improve. Report: `experiments/S23_IMAGE_SIZE_STUDY_REPORT.md`; scores in the local results folder.
* Decision: main table at 640 for all models; 960 confirmed on the official split for both models (3 seeds, then 5 if the interim rule passes). Notebooks `conf960_A_ecr_frac`, `conf960_B_yolo11n`.
* Evaluation scripts now test at the training size (`--imgsz`); 640 results unchanged.

## 2026-12-12 (evening) — Missing baselines prepared

* Configs `B4_yolov10n_flat`, `B5_yolo12n_flat` (YOLO11n's settings) and `B6_rtdetr_l` (same, except RT-DETR's own AdamW recipe); notebooks `base_A` to `base_D`; guide `notes/29_BASELINE_RUNS_PLAN_AND_GUIDE.md`.
* Cost: about 12 GPU-hours for the three YOLO baselines (5 seeds each), about 12 to 20 for RT-DETR-L (3 seeds).
* To start only after the image-size study fixes the size (640 assumed).

## 2026-12-12 (later) — Image-size study ready for Kaggle

* Your decision: run step 1 of the tuning plan and report it in the paper as an image-size sensitivity study.
* New: `--tune-fold` (official training images only), configs `*_img800` / `*_img960` for YOLO11n and ECR-Frac, corruption strength scaled with image size, per-view backward pass so that ECR-Frac fits on a T4 at 960, AP by fracture size, `scripts/imgsz_table.py` (LaTeX / Markdown / CSV table). Unit tests: 126 pass.
* Two notebooks: `notebooks/imgsz_A_fold0.ipynb`, `notebooks/imgsz_B_fold1.ipynb` (6 runs, about 7 h each). Rules and guide: `notes/28_IMAGE_SIZE_STUDY_PLAN_AND_GUIDE.md`.
* Paper framing agreed with you: a robust, transferable fracture detector that beats YOLO11n, the base paper and several baselines (YOLOv8n, v10n, 11n, 12n, RT-DETR, retrained LiteFracNet) under the same settings. RT-DETR has not been trained yet.

## 2026-12-12 — Tuning status, gap to SOTA, top-journal list, wrist dataset

* No hyperparameter or augmentation tuning was ever done (135 runs, one setting). Tuning plan with equal budget for YOLO11n and ECR-Frac proposed: about 50–95 GPU-hours, starting with image size (14 h). Awaiting your go.
* Correction: ECR-Frac starts from COCO weights and the LiteFracNet re-implementation from scratch; with both from scratch ECR-Frac is ahead in mAP50 (+0.75) and behind in mAP50-95 (−1.05).
* Wrist-Fracture-Images checked: 90 wrist X-rays, 93 boxes on 45 images, no licence file; usable only as a small external test set.
* Note: `notes/27_TUNING_PLAN_SOTA_GAP_AND_WRIST_DATASET.md`.

## 2026-12-11 (evening) — Stage 4: ECR-D not kept; direction reconsidered

* 5 runs verified (commit d41ab4b). ECR-D 92.23 ± 0.26 / 51.38 ± 0.91: vs YOLO11n +1.50 / +0.98 (rule 1 pass); vs ECR-Frac +0.34 / −0.23 and vs ECR-B04 +0.07 / −0.28 (rules 2–3 fail). Not kept.
* All degradation-aware variants sit on one plateau (91.8–92.2 / 51.1–51.7). Models separate only on robustness (+15–18) and FracAtlas transfer (fracture prior +3.0, with ECR-Frac +4.0, 5/5).
* Report and recommended direction (robustness-and-transfer method paper: ECR-Frac + fracture prior, one control run, test-split evaluation, writing): `experiments/S22_STAGE4_ECR_D_RESULTS_AND_DIRECTION.md`. Awaiting your decision.

## 2026-12-11 (later) — Option B: ECR-D built as the final pre-registered attempt

* Your choice: option B. ECR-D = ECR-Frac + the ECR-B04 degradation head on both views, trained on ECR-Frac's own corruption labels (`src/ecr_frac/consistency.py`, `configs/ECR_D_ecr_frac_degpred.yaml`; differs from ECR-Frac only in `ecr.deg_alpha: 0.5`). Plain YOLO11n at inference.
* 5 new tests (108 pass); notebook `notebooks/stage4_ecr_d.ipynb` (seeds 0–4, about 6.5 h) passed a local dry run. Rules and guide: `notes/26_STAGE4_ECR_D_PLAN_AND_GUIDE.md`.

## 2026-12-11 — Stage 3: ECR-Frac's own components not shown; direction decision needed

* 11 runs verified (commit 7de3fbe). Report `experiments/S21_STAGE3_RESULTS_REPORT.md`.
* From scratch (5 seeds): ECR-Frac 90.18 / 49.39 vs YOLO11n 90.79 / 50.43 and LiteFracNet re-implementation 89.44 / 50.44: rule 1 fails (robustness still +17).
* Pretrained ablation (5 paired seeds): corruption augmentation alone 91.75 / 51.11; uniform consistency 90.94 / 50.19; ECR-Frac 91.89 / 51.61; PDAD-style degradation predictor 92.16 / 51.66. ECR-Frac beats uniform consistency (+0.95 / +1.42) but not augmentation alone (+0.14 / +0.50) or the PDAD-style model: rule 2 fails.
* The gain over YOLO11n comes mainly from training on degraded images. Paper direction put to you.

## 2026-12-10 — Stage 2c: integrated method not kept; method = ECR-Frac; Stage 3 ready

* 15 runs verified (commit 1e68a62). Report `experiments/S20_STAGE2C_RESULTS_REPORT.md`.
* Official split, 5 seeds: YOLO11n 90.74 / 50.40; ECR-Frac 91.89 / 51.61; fracture-prior start 91.12 / 49.60 (FracAtlas 9.2 vs 6.2, 5/5); ECR-Frac + fracture prior 91.61 / 50.82 (FracAtlas 10.2).
* Rules (S19): 1 pass (narrow), 2 fail (+0.42 mAP50-95 < +0.5), 3 fail (integrated below ECR-Frac in mAP50-95 in 5/5 seeds), 4 pass. Decision: the paper's method is ECR-Frac (evidence-conditioned region/context consistency); the fracture prior is a studied variant for cross-dataset use.
* New: `configs/ECR_M_ecr_frac_scratch.yaml`; notebooks `stage3_A_ecr_scratch_s012`, `stage3_B_ecr_scratch_s34`, `stage3_C_ecr_ablation_s34`; guide `notes/25_STAGE3_KAGGLE_GUIDE.md`; Stage 3 rules fixed in S20 section 7.

## 2026-12-09 (later) — Stage 2: both components pass on the grouped folds; integrated method ready

* 10 grouped-fold runs verified (commit 8840543). Report `experiments/S19_STAGE2_RESULTS_REPORT.md` (per-fold values kept in local results).
* ECR-Frac (evidence-conditioned region/context consistency) and the fracture-prior start each pass the notes/19 module rule (mean gain positive in both metrics, 4 of 5 folds). The fracture prior's gain is the more stable one; ECR-Frac's is clearest on the official split.
* New: integrated method `configs/ECR_FP_ecr_frac_fprior.yaml` (ECR-Frac trained from the fracture-prior weights); notebooks `stage2c_A_combined_cv`, `stage2c_B_fprior_official`, `stage2c_C_combined_official` (dry run passed); guide `notes/24_STAGE2C_KAGGLE_GUIDE.md`; Stage 2c rules fixed in S19 section 5.

## 2026-12-09 — Stage 1 results: ECR-Frac confirmed, LiteFracNet not reproduced; Stage 2 notebooks ready

* All 12 Stage 1 runs verified (commit f5a98d3, T4, full epochs). Report `experiments/S18_STAGE1_RESULTS_REPORT.md`.
* 1a LiteFracNet re-implementation (from scratch, 3 seeds): 89.4 ± 0.2 mAP50, 50.4 ± 0.7 mAP50-95; not reproduced (rule ≥ 92.5; paper 93.46). Below our from-scratch YOLO11n in mAP50 (−1.4), equal in mAP50-95; 2.8× slower training.
* 1b ECR-Frac (evidence-conditioned region/context consistency), 5 paired seeds vs COCO-pretrained YOLO11n: +1.15 mAP50 (4/5 positive, p = 0.032), +1.21 mAP50-95 (5/5, p = 0.027): confirmed. Lower seed spread; robust to corruptions; FracAtlas unchanged; zero inference cost.
* 1c grouped 5-fold CV baseline: done; it is the paired reference for Stage 2.
* Stage 2 approved by you ("proceed for stage"); Kaggle guide `notes/23_STAGE2_KAGGLE_GUIDE.md`.
* New: config `FP_M1c_yolo11n_flat` (Stage 1c recipe started from the fracture-prior weights), notebooks `stage2_A_ecr_cv` and `stage2_B_fprior_cv` (dry-run passed). 103 tests pass.

## 2026-12-08 (evening) — Stage 1 approved; three Kaggle notebooks ready

* LiteFracNet re-implemented from the paper (`src/litefracnet/`, `configs/models/litefracnet.yaml`): C3-CFormer, C2Mona, OFPN neck with MFM (modulation fusion), SPDConv and OmniKernel, FED-Head. 2.40 M parameters, 7.9 GFLOPs (paper 2.41 M, 8.1). Config `LFN_litefracnet_scratch` = our from-scratch YOLO11n recipe with this model. 6 new tests (103 pass).
* Notebook generator now runs several runs in one session with a 12-hour guard. Notebooks: `stage1_A_litefracnet` (LiteFracNet seeds 0–2), `stage1_B_ecr_confirm` (ECR-Frac and YOLO11n, seeds 3–4), `stage1_C_cv_baseline` (YOLO11n folds 0–4). 30-epoch check and 1-epoch dry run of all three passed locally.
* Guide and rules: `notes/22_STAGE1_PLAN_AND_KAGGLE_GUIDE.md`. Next: run A, B, C on Kaggle (about 13–14 GPU-h).

## 2026-12-08 (later) — Full review: every method, comparison articles, why methods fail, path forward

* New `notes/21_FULL_REVIEW_WHY_METHODS_FAIL_AND_PATH_FORWARD.md` (your request): all 6 method families (MF-YOLO, ECR-Frac, architecture screening, FracEvi-YOLO, FracEdge-YOLO, FracPrior-YOLO) with design, implementation and results vs baseline; comparison articles; root causes; literature crawl; mistakes; recommended path.
* Main findings: every model sits on the same plateau (about 90–92 mAP50, 49–52 mAP50-95); with 5 seeds the validation split can only detect gains of about 1.8 mAP50 / 2.9 mAP50-95; LiteFracNet chose its modules from about 24 single-run alternatives (expected chance "gain" +2.1 mAP50) and its other baselines are 5–8 points below our reproduction; the split of its tables is not stated.
* Re-reading: ECR-Frac (evidence-conditioned region/context consistency) is the only method positive in both clean metrics over 3 seeds (+1.0 / +0.8, pretrained regime); it was stopped for missing its robustness target.
* Recommended Stage 1 (about 15 GPU-h): re-implement LiteFracNet under our protocol; confirm ECR-Frac with seeds 3–4; grouped 5-fold cross-validation of the baseline. Awaiting your decision.

## 2026-12-08 — M1c, M2, M3 screened: none kept; direction decision needed

* vs baseline YOLO11n (5-run mean 90.8 / 50.4): M1c (fracture-prior pretraining with box-style harmonisation) +0.2 / −1.4; M2 (subtle-fracture scale path) −1.0 / −0.9; M3 (noise-aware box learning) −1.1 / −0.7. Last-20-epoch means give the same order. None kept (pre-registered rule).
* FracAtlas AP50: M1c 7.0 (M1 9.3, baseline 3.3); M2 3.8; M3 4.1.
* Across 19 from-scratch method variants (four families): none above the baseline mean in both metrics. Report `experiments/S17_FRACPRIOR_M1C_M2_M3_REPORT.md`.

## 2026-12-07 — M1c pretraining checked; M2 and M3 built for parallel screening

* M1c pretraining (GRAZPEDWRI-DX boxes ×1.33 / ×1.19): held-out mAP50 92.6, mAP50-95 55.5; Kaggle read the harmonised labels (19,352 images, 6,487 without fracture). On HBFMID training images its boxes are now 0.97 × 0.96 of HBFMID size (was 0.75 × 0.84).
* Built M2 (subtle-fracture scale path, stride-4 detection level, `configs/models/yolo11n-p2.yaml`, +2.9 % parameters) and M3 (noise-aware box learning, Gaussian edge-distribution targets with σ = max(5 % of box side, 0.5 bin), `src/mf_yolo/noise_box.py`). Configs `FP_M2_yolo11n_scratch`, `FP_M3_yolo11n_scratch` (each = baseline + one module). Design `notes/20_FRACPRIOR_M2_M3_DESIGN.md`; tests `tests/test_fracprior_m2_m3.py`.
* Next (Kaggle, in parallel): M1c, M2, M3 × seeds 0–2.

## 2026-12-06 (later) — M1b (fresh box branch) result: not kept; M1c (box-style harmonised pretraining) prepared

* M1b vs same-seed baseline YOLO11n: mAP50 −1.1 (+2.1, −5.3, −0.1; seed 1's best checkpoint is epoch 100), mAP50-95 −2.2 (−1.6, −2.7, −2.3), recall +4.6; FracAtlas AP50 8.7. Fails the module rule.
* Resetting the box branch changed nothing (same validation box-distribution loss 2.98): the box style lives in the pretrained features. COCO pretraining does not lower mAP50-95, so the cause is GRAZPEDWRI-DX-specific.
* Measured on HBFMID training images: pretrained boxes are 0.75× the width and 0.84× the height of HBFMID boxes.
* New: M1c, pretraining on GRAZPEDWRI-DX boxes enlarged ×1.33 / ×1.19 (`box_scale`, `configs/PRE_grazpedwri_fracture_harmonised_yolo11n.yaml`, `configs/FP_M1c_yolo11n_scratch.yaml`); pretraining notebook defaults to it. Report `experiments/S16_FRACPRIOR_M1B_REPORT.md`.

## 2026-12-06 — M1 (fracture-prior pretraining) result: not kept as built; M1b prepared

* Pretraining on GRAZPEDWRI-DX: fracture mAP50 91.4 / mAP50-95 53.3 on 277 held-out patients (3.9 h).
* M1 vs same-seed baseline on HBFMID validation: mAP50 +0.5 (+0.6, −0.1, +1.0), mAP50-95 −1.9 (−1.3, −2.7, −1.6), recall +4.5. Fails the module rule.
* FracAtlas zero-shot AP50 3.3 → 9.3 (every M1 run above every baseline run).
* Causes measured: M1 learns 3× faster but its mAP50-95 stops rising at ~epoch 150 (box over-fitting); the pretrained model's boxes are ~0.54× the area of HBFMID's (different box style), and M1 copies the box branch.
* New: M1b (fresh box branch), config `FP_M1b_yolo11n_scratch` (`pretrained_reinit: ["model.23.cv2"]`, `src/mf_yolo/transfer.py`). Report `experiments/S15_FRACPRIOR_M1_REPORT.md`, figure `experiments/figures/m1_training_curves.png`.

## 2026-12-05 (later) — FracPrior-YOLO (Fracture-Prior YOLO): first test prepared

* HBFMID weaknesses measured (`notes/19_HBFMID_WEAKNESSES_AND_METHOD_PLAN.md`): subtle and small fractures missed (Greenstick 4 of 10, small boxes 21 % vs 6 %), loose boxes (median IoU 0.69 for Transverse Displaced), very little data (449 source images). Not weaknesses: subtype confusion, false alarms.
* M1 (fracture-prior pretraining) data built from GRAZPEDWRI-DX with `scripts/prepare_grazpedwri.py`: fracture class only, 8-bit, longest side 640 px; split by patient 95/5 (train 19,352 images / 5,814 patients / 17,164 fracture boxes; monitoring 974 / 277 / 925); one corrupt source PNG skipped. The 5 % part only monitors pretraining; it is not a benchmark.
* Grouped 5-fold cross-validation on all 1,539 HBFMID images (your approval: "yes add 5 fold"): `src/mf_yolo/cv.py`, folds fixed in `configs/cv/hbfmid_grouped_5fold.csv`; every augmented version of a source image stays in one fold; 299–321 images per fold. Segmental occurs in only 4 source images, so one fold has no Segmental box (mAP of that fold averages the 9 classes present).
* Code: `train.py --fold k`; `dataset: grazpedwri` for pretraining; `pretrained: "find:<RUN_ID>"` finds the pretraining weights in Kaggle inputs. Configs `PRE_grazpedwri_fracture_yolo11n` (80 epochs) and `FP_M1_yolo11n_scratch` (identical to `B2_yolo11n_scratch` except the starting weights). New notebook `notebooks/kaggle_pretrain.ipynb`; `FOLD` in `notebooks/kaggle_train.ipynb`. Tests `tests/test_cv_pretrain.py`.
* Next (Kaggle): upload the pretraining set, run the pretraining notebook once, then FP_M1 seeds 0–2 on the official split.

## 2026-12-05 — All results in one table; FracAtlas failure check done

* `experiments/S14_ALL_RESULTS_AND_FRACATLAS_CHECK.md` + figure `experiments/figures/all_runs_vs_noise.png`: every run, seed, mean and difference from baseline, with published numbers (base article, ASES 2025, LiteFracNet). The seed-0 baseline run (89.9 mAP50) is the lowest of five identical runs, which is why seed-0 comparisons looked like gains.
* FracAtlas check: FracAtlas fractures are 2.2× smaller at 640 px (91 % of images are 373 × 454 px, wide view); contrast fixes do nothing; 3 × 3 tiling raises AP50 5.4 → 8.4 (scratch) / 6.9 → 10.0 (pretrained); a perfect zoom reaches only ≈ 14 %, so appearance (low resolution, blur, grey background, implants) is the larger cause; AP10 is 3–4× AP50 (box style).

## 2026-12-04 (later still) — Why published HBFMID papers report gains and we did not

* Of 15 published records, 6 are classification papers, 3 benchmark existing YOLOs, 5 change the data or split (extra data, own split, k-fold, composite); only LiteFracNet is a new detector on the official split.
* LiteFracNet's YOLO11 baseline (90.03) matches ours (90.8 ± 0.7); its +3.4 mAP50 gain is unverified (no code; single-run ablations).
* Our own seed-0 runs would have shown +1.4 to +2.4 mAP50 "gains" for five methods if reported as single runs; the identical-model control alone showed +0.5. Analysis: `notes/17_PUBLISHED_GAINS_VS_OURS.md`.

## 2026-12-04 (later) — FracEdge-YOLO gate failed; noise limit of HBFMID validation measured

* Seed-1 reference 0.916 / 0.509. Two-seed mean vs reference: M34 (border refinement head + high-precision box loss) −0.6 mAP50 / +0.4 mAP50-95; full 0.0 / −0.6; M3 alone neutral. Gate FAIL; FracEdge-YOLO stopped.
* Five identical YOLO11n runs: mAP50-95 0.504 ± 0.012, range 2.9 points (same seed: 0.523 vs 0.494). Detecting +1 point needs ~24 seeds per arm; +3 needs 3. 23 variant runs: 0.497 ± 0.010.
* Recommendation: re-target the method to cross-dataset generalisation (HBFMID → FracAtlas zero-shot AP50 ≈ 0.03–0.05; 4,083 test images). Report `experiments/S13_FRACEDGE_GATE_AND_NOISE_REPORT.md`. Awaiting your decision.

## 2026-12-04 — FracEdge-YOLO version 2 and control run (seed 0)

* Control (our code, all modules off) 0.904 / 0.500 vs standard YOLO11n 0.899 / 0.510: no systematic cost (last-20 mean 0.482 vs 0.486), but same-seed runs differ by 1.0 → noise floor ±1. Reference per seed = mean of both runs (fixed before seed 1).
* Version 2: M34 (border refinement head + high-precision box loss) 0.919 / 0.513 (+1.7 / +0.8 vs reference; recall 0.903); full 0.914 / 0.506 (+1.2 / +0.1); M4 alone 0.900 / 0.482 (−2.3). Loss fix worked (version 1 → 2: full 0.487 → 0.506, M34 0.485 → 0.513).
* Next: seed 1 of M34, full, control; M3 alone seed 0. Report `experiments/S12_FRACEDGE_V2_AND_CONTROL_REPORT.md`.

## 2026-12-03 (night) — FracEdge-YOLO batch E2 (seed 0); version 2 with balanced losses

* Seed 0 vs YOLO11n (0.899 / 0.510): full 0.900 / 0.487; M3+M4 0.882 / 0.485; M1+M2 0.904 / 0.499; M4 0.875 / 0.489.
* Cause found in training logs: M3 losses 3–5× larger than YOLO's (box loss 5.3 vs 1.0); fixed α = 3 slows early training (epoch 50: 0.076 vs 0.189).
* Version 2 (fixed before running): YOLO-style weighting, total localisation weight unchanged, α ramps 1 → 3. 83/83 tests; GPU check: epoch-1 losses equal the null control. Null control `EDGE_none` added. Report `experiments/S11_FRACEDGE_E2_REPORT.md`.

## 2026-12-03 (evening) — FracEdge-YOLO approved and built

* Your approval ("proceed"). Complete plan: `notes/16_FRACEDGE_YOLO_COMPLETE_PLAN.md`.
* Code `src/fracedge/`: M1 `WaveletDown` (layers 3, 5, 17, 20), M2 `DetailInjection` (layer 2 → 16), M3 `BorderRefine` (±8 px, 2-px steps, 5×9 samples per edge), M4 Alpha-CIoU (α = 3). All zero-initialised: the assembled model gives exactly YOLO11n's output at start (tested).
* 81/81 tests (12 new, incl. half-precision fused inference); GPU smoke runs pass for full, M3+M4, M1+M2, M4; evaluation, robustness and fp16 validation load the weights. Parameters 2.78 M (+7.3%); smoke speed equal to YOLO11n.
* Configs `EDGE_{full,M34,M12,M4,M1,M2,M3}_yolo11n_scratch.yaml`; stage E2 (seed 0) and E3 (seed 1) registered.

## 2026-12-03 (afternoon) — Deep analysis after FracEvi-YOLO; new integrated method proposed

* Your feedback: one integrated multi-module method is required, not single techniques.
* New local measurements on YOLO11n weights: median IoU of found fracture boxes 0.735; edge error 5–7 px (below the 8-px grid), random, no bias; small fractures worst (median IoU 0.689 vs 0.778); box voting after detection does not raise mAP50-95.
* Proposed FracEdge-YOLO (Fracture Edge-precise YOLO): M1 Wavelet Detail-Preserving Downsampling, M2 High-Resolution Detail Injection, M3 Border Refinement Head, M4 High-Precision Box Objective — one chain aimed at box-edge precision. Design, novelty, ablation plan and odds in `notes/15_FRACEDGE_YOLO_DESIGN.md`. Awaiting approval.

## 2026-12-03 (Batch 2) — FracEvi-YOLO stopped: two-seed screening gate failed

* Seed 1 paired with YOLO11n seed 1 (0.918 / 0.523): B+D 0.909 / 0.515, D 0.904 / 0.494, C 0.883 / 0.512.
* Two-seed mean differences: B+D +0.75 mAP50 / −1.3 mAP50-95; D −1.1 / −2.15; C −1.9 / −0.8. All fail. B+D's seed-0 gain was seed noise; robustness equal to baseline.
* Cross-attempt finding: fractures are found (pooled fracture AP50 0.896) but box edges are imprecise (pooled AP50-95 0.409); changes tend to raise recall and loosen boxes.
* Rethink options R1 (reproduce LiteFracNet's cross-scale neck), R2 (box-boundary-ambiguity method), R3 (data-centric / domain pretraining) sent for decision. Report: `experiments/S10_FRACEVI_BATCH2_VERDICT.md`.

## 2026-12-03 (late night) — FracEvi-YOLO Batch 1 (seed 0) analysed; fp16 crash fixed

* FE_full and FE_C crashed at Ultralytics' final fp16 validation (quality head dtype; evidence head can overflow in fp16). Fixed, regression test added, 69/69 tests. Not seen locally because the local GPU trains without AMP. Their metrics recovered from the notebook training logs (checked against the complete runs).
* Seed 0 versus YOLO11n seed 0 (0.899 / 0.510): A 0.898 / 0.485; D 0.892 / 0.497; B+D 0.925 / 0.492 (recall 0.888 vs 0.809, held-out corruption 0.328 vs 0.317); C 0.896 / 0.505; full 0.900 / 0.460.
* Full model and Module A (as built) dropped. Batch 2 = seed 1 of B+D, D, C. Report: `experiments/S9_FRACEVI_BATCH1_REPORT.md`.

## 2026-12-03 (night) — FracEvi-YOLO built and tested

* Code in `src/fracevi/`: Module A `ASKBottleneck` (horizontal, vertical, 45° and 135° depthwise strip kernels, k = 11, per-pixel softmax selection) in backbone layers 6 and 8; Module D `EvidenceHead` on layers 4 and 6 (box-derived Gaussian targets, focal heat loss, weight 0.5); Module B `EGF` replaces the four neck Concat layers (zero-initialised gate, starts as an exact Concat); Module C `QualityNet` multiplies class scores by a quality learned from the box distributions.
* Parameters: YOLO11n 2.59M; A 2.48M; D 2.74M in training (2.59M deployed, head dropped); B+D 2.74M; C 2.59M; full 2.63M (+1.4%).
* 68/68 unit tests; GPU smoke training passes for full, A, B+D, C; evaluation and robustness scripts load the saved weights.
* Configs `FE_{A,D,BD,C,AD,ABD,full}_yolo11n_scratch.yaml`; 14 screening runs registered (FE-S1, FE-S2). FEH and MF-YOLO v2 runs marked PAUSED.

## 2026-12-03 (evening) — Your request: integrated multi-module method

* Module-by-module breakdown of published fracture method papers (LiteFracNet, FDEA-Net, BF-YOLOv11n, Fracture-YOLO, FracDetNet, SCFAST-YOLO).
* Proposed FracEvi-YOLO: A orientation-selective strip-kernel block, B evidence-guided gated fusion neck, C distribution-guided quality head, D fracture-evidence head (FEH), E corruption-augmentation recipe. MF-YOLO v2 left out. Plan and odds in `notes/12_FRACEVI_YOLO_DESIGN.md`. FEH/MF2 screening runs paused at your request.

## 2026-12-03 (later) — New-method analysis; FEH-YOLO and MF-YOLO v2 built

* Analysis `notes/11_NEW_METHOD_IDEAS.md`: why published gains look large (single runs, ±0.9 seed spread), publishable standard = 5 paired seeds + paired t-test (LiteFracNet's standard), ranked ideas.
* Implemented FEH-YOLO (`src/mf_yolo/feh.py`) and MF-YOLO v2 (`mode: mf_dec`); 57/57 tests; GPU smoke runs pass. Configs `FEH_yolo11n_scratch`, `MF2_yolo11n_scratch`.

## 2026-12-03 — Architecture-family screening; robustness table complete

* YOLOv8n / YOLOv10n / YOLO12n / YOLO26n from scratch (seed 0): mAP50 0.910 / 0.914 / 0.903 / 0.895 vs YOLO11n 0.908 ± 0.009 → no family ≥ +2 points.
* ECR-M seed 2 robustness computed (0.381); ECR-M 3 seeds 0.384 ± 0.011 held-out.
* Recommendation: write paper A now; last new-method test = reproduce LiteFracNet's cross-scale neck (C2b) under our protocol. Report: `experiments/S8_ARCH_SCREENING_REPORT.md`.

## 2026-12-02 (night) — C2 checks; robustness table completed (except ECR-M seed 2)

* Robustness of ECR-B04 seed 0 and B2-scratch seed 1 computed locally from weights. ECR-M seed 2: wrong file received (report zip), weights requested again.
* C2: directional-edge module already published (Bone-MSCA, Sensors 2025); MRI vs X-ray no accuracy gap; HBFMID max resolution 640 → three ideas dropped.
* Architecture-family screening configs (YOLOv8n, YOLOv10n, YOLO12n, YOLO26n from scratch) built and smoke-tested; sent to you.

## 2026-12-02 (evening) — Gates C-G0 / C1 and full robustness table

* 13 runs verified (commit 41fa497). 3 runs used an old notebook copy (no robustness step): weights requested.
* Gate C-G0 PASS: B2-scratch mAP50 0.908 ± 0.009 (paper: 0.900 ± 0.003).
* Gate C1 FAIL: MF-YOLO from scratch mAP50 +0.005, mAP50-95 −0.024 (all seeds), recall +0.049 → MF-YOLO stopped in both regimes.
* Robustness: corruption augmentation (ECR-B01) remains best on held-out corruptions (0.414); ECR-B03 0.397, ECR-B04 0.394, ECR-M 0.385.
* Next: C2 new architecture module (from scratch). Report: `experiments/S7_SCRATCH_GATES_AND_ROBUSTNESS_REPORT.md`.

## 2026-12-02 (later) — Your decision: A + B now, C (new method) as the goal

* ECR-B04 (training-only degradation predictor) implemented (`src/ecr_frac/degradation_head.py`); labels verified to reach the loss; 53/53 tests.
* LiteFracNet protocol verified from full text: from scratch, 300 epochs, 5 seeds, YOLO11 90.03 ± 0.31 vs 93.46 ± 0.34 mAP50.
* New-method track: scratch configs `B2_yolo11n_scratch`, `M1_mf_yolo11n_scratch`; gates C-G0 / C1 / C2 in `notes/10_NEW_METHOD_TRACK.md`.
* Run list (≈13 GPU-h) sent.

## 2026-12-02 — ECR-Frac go/no-go: NO-GO

* ECR-M (ECR-Frac) and ECR-B03 (uniform consistency control), seed 0, verified (commit fe43c47).
* Held-out-corruption mean mAP50-95: ECR-M 0.396, ECR-B03 0.425, ECR-B01 (corruption augmentation) 0.444 (s0) / 0.414 (3-seed mean). Clean: ECR-M 0.485 vs ECR-B01 0.505. All three go conditions failed → ECR-Frac stopped.
* Options A (robustness benchmark/analysis paper, recommended), B (PDAD-style degradation predictor), C (new idea) sent for decision. Report: `experiments/S6_ECR_ROUND1_REPORT.md`.

## 2026-12-01 (later) — ECR-Frac implemented

* `src/ecr_frac/consistency.py`: two-view training (clean + corrupted per batch; region/context/whole corruption on GPU), localisation consistency (DFL KL) weighted by teacher IoU × (1 + γ·evidence degraded), subtype consistency term; `ECRTrainer`.
* Configs: `ECR_B03_uniform_consistency`, `ECR_M_ecr_frac`. 51/51 unit tests pass; GPU smoke runs pass.
* Local 15-epoch ECR-M stability run: stable (mAP50-95 0.462 at epoch 15). Local slowness = 6 GB VRAM overflow (7.4 GB needed at batch 16 fp32); on T4 with AMP ≈ 2.1× a baseline step (~1.4 h/run).
* Sent to you: ECR-M seed 0 and ECR-B03 seed 0 (go/no-go round).

## 2026-12-01 — ECR-B01 results; Gate ECR-G2 closed

* ECR-B01 (YOLO11n plain-head baseline + corruption augmentation), 3 seeds verified (commit 14f9eed). Seen-corruption mean mAP50-95 0.289 → 0.484 (96% of clean kept); held-out corruptions 0.327 → 0.414 (82%); clean unchanged.
* Read Xue et al. 2026 (CLAHE/P2 evaluation on FracAtlas; no robustness training) and Gu & Chen 2026 (PDAD: degradation-parameter predictor + restoration branch). Gate ECR-G2 (novelty lock): PASS, scoped to region-evidence-conditioned, localisation-focused consistency.
* Proposed next round: ECR-B03 (uniform consistency), ECR-M (ECR-Frac), optional ECR-B04 (degradation-parameter predictor). Awaiting your OK. Report: `experiments/S5_ECR_B01_AND_NOVELTY_REPORT.md`.

## 2026-11-30 (evening) — MF-YOLO stopped; ECR-Frac Gate G1 passed

* 12 low-data runs verified (commit 963c56b). MF-YOLO (morphology-factorized head) = YOLO11n plain-head baseline at 25% and 50% data (mAP50-95 0.151 vs 0.151; 0.324 vs 0.328). **MF-YOLO stopped as main method.**
* ECR-Frac (evidence-conditioned region/context consistency) training-free diagnostics on the 3 baseline checkpoints: Gate ECR-G1 (region-vs-context go/no-go) PASS in all seeds. Region-only corruption removes up to half of detections; same-size random patch ≈ no effect; subtype accuracy stays 95–99% → design narrowed to localisation-focused, region-conditioned consistency. Baseline very noise-fragile (mild noise: recall 0.85 → 0.31).
* Report: `experiments/S4_LOWDATA_AND_ECR_G1_REPORT.md`.

## 2026-11-30 — Approved: low-data test, ECR-Frac checks, ECR-Frac novelty

* `docs/GLOSSARY.md`: every short code with its full name (your instruction: always write full names).
* MF-YOLO (morphology-factorized head) low-data test: 12 runs sent to you (B2 YOLO11n plain-head baseline and M1 MF-YOLO on 25% and 50% of training families, seeds 0–2).
* ECR-Frac (evidence-conditioned region/context consistency): training-free diagnostics `src/ecr_frac/diagnostics.py` — D00 clean, D01 whole-image corruption, D02 fracture region vs surrounding context vs area-matched random patch; Gate ECR-G1 rule pre-specified in `src/ecr_frac/gate_g1.py` before any real run. Tested on a local 20-epoch model (4 min per model).
* ECR-Frac concept copied into repo (`notes/07`) with the test-set dependence wording removed; novelty check `notes/08`: novelty rests on separate localisation/subtype weights driven by region vs context; two 2026 Sci Rep papers paywalled (PDFs requested).
* Waiting on you: 3 baseline weight files, 12 low-data runs, 2 PDFs.

## 2026-11-29 — Round 2 analysed (3-seed verdict)

* 7 runs verified (B2 s1–2, M1 s1–2, A4, A5, W1; commit d1229f4, no code change).
* 3-seed result: M1 ≈ B2 on every metric (mAP50-95 0.504 vs 0.507, paired diff −0.003, CI ±0.05; last-20 mean identical). A4/A5/W1 do not change this. Criterion 1 not met.
* Prepared option A (low-data test): fixed 25%/50% family subsets (`configs/subsets/`, `scripts/make_subsets.py`), subset support in `data.py`/`train.py`, 4 configs; smoke test passed; 33 tests pass.
* Waiting: your choice among options A/B/C (`experiments/S3_ROUND2_REPORT.md`).

## 2026-11-28 (evening) — Go/no-go round S1–S2 analysed

* 6 Kaggle runs (B1, B2, B3, H1, M1, R1; seed 0) verified: same commit 8aa30a0, T4, correct counts, 200 epochs, tests passed. ~0.65 GPU-h per YOLO11n run.
* Result: weak signal. M1 ≈ B2 (best-checkpoint mAP50-95 0.501 vs 0.517; last-20-epoch mean 0.478 vs 0.474). M1 > R1 on all main metrics (clinical > random grouping). FracAtlas zero-shot uninformative (AP50 ~0.07 for all).
* Next: B2/M1 seeds 1–2, A4, A5, W1 (7 runs). Report: `experiments/S2_GO_NOGO_REPORT.md`.

## 2026-11-28 (afternoon) — I1 locked, parallel start

* Built `src/mf_yolo/` (data helpers, training entry point), baseline configs B1/B2/B3, and the Kaggle notebook `notebooks/kaggle_train.ipynb`.
* Local smoke test (Ultralytics 8.4.220, 1 epoch, 5% data, local GPU): pipeline trains, saves, reloads and validates; report zip ≈ 3 MB.
* P2 novelty lock done: `literature/NOVELTY_MATRIX.md`. Closest mechanism is YOLO9000/WordTree (2017); contribution scoped to the fracture-morphology tree × displacement factor graph, TAL-compatible pseudo-logits, long-tail correction, and FracAtlas test. Added control W1 (WordTree-style).
* P4 implementation done: `taxonomy.py`, `compose.py`, `head.py`, `loss.py`, `model.py`, 16 head/loss configs; 33 unit tests pass (incl. worked example); M1 1-epoch GPU smoke run trains, saves, reloads, validates.
* P3 draft protocol `experiments/PROTOCOL.md`; full registry of 50 training runs + 2 inference notebooks.
* Local 20-epoch sanity runs (not protocol): pipeline OK for both; M1 slightly behind B2 mostly because of Segmental (3 val boxes). Proposed a more stable primary metric in PROTOCOL.md §7b. Details `experiments/sanity_local/README.md`.
* Kaggle: first B2 attempt failed (HBFMID not attached); finder made robust; user re-running.

## 2026-11-28 (later) — Your answers applied

* Official publisher split used as-is; split-similarity analysis removed from the repo.
* FracAtlas approved as the external generalization set.
* Repo pushed to GitHub (push approved).
* Wrote the detailed I1 design and Q2–Q4 assessment: `notes/05_I1_DETAILED_DESIGN.md`.
* No clinicians available: replaced "clinician check" with literature justification (AO/OTA 2018, AO PCCF) + random-grouping control + Linear sensitivity runs in `notes/05`.
* Wrote the step-by-step I1 walkthrough with worked numbers, shapes, code sketches, Kaggle flow and run order: `notes/06_I1_WALKTHROUGH.md`.
* Wrote the end-to-end execution plan (phases P2–P9, owners, gates, ~10-week timeline, risks, journals): `docs/EXECUTION_PLAN.md`.
* Waiting: your approval of the plan and the I1 lock.

## 2026-11-28 — Phase 1 (data, base article, literature, ideas)

**Done**
1. Cloned `nithoukhan1/multi-modal` (was empty) into `E:\PhD\Admitted\Research\Project 3\HBFMID\multi-modal`; created `docs/ notes/ literature/ experiments/ manuscript/ notebooks/ scripts/ reports/`.
2. Wrote and ran `scripts/data_audit.py` (read-only) → `reports/data_audit/`.
3. Data report `notes/01_DATA_REPORT.md`. Key findings: 35:1 long tail; test lacks Linear/Segmental; Healthy boxes ~55% of image vs ~2% for fractures; Comminuted–MRI confound.
4. Read the full base article (Parvin & Rahman 2024) → `notes/02_BASE_ARTICLE_SUMMARY.md` with 11 limitations.
5. Analysed the 15-paper inventory `HBFMID_Literature.json` + web novelty checks → `literature/03_LITERATURE_REVIEW_AND_GAPS.md` (gaps G1–G7).
6. Five candidate ideas with scoring → `notes/04_CANDIDATE_IDEAS.md`; recommended I1 (morphology-factorized detection head) with FracAtlas external test.

**Also reviewed:** your earlier material in `..\..\HMFMID\` (LiteFracNet fresh-start plan, ECR-Frac and CM-FracNet concepts). I1 generalises CM-FracNet; ECR-Frac and LiteFracNet extension are kept as reserves (I4, I5).

**Not done / skipped**
* González et al. 2025 hip-fracture paper: not found locally or in the project library; skipped.
* No training.

**Next**
* Your decision on the main idea.
* Then Phase 2: full-text novelty matrix for the chosen idea.
