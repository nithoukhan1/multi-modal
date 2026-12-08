# 22 — Stage 1: three parallel Kaggle notebooks (plan, rules, LiteFracNet re-implementation, step-wise guide)

Date: 2026-12-08. Approved by the user: "Lets try stage 1 … run all these in parallel separate notebooks guide me
steppwise with explanation." Background and reasons: `notes/21_FULL_REVIEW_WHY_METHODS_FAIL_AND_PATH_FORWARD.md`, Part 6.

## 1. The three notebooks

| Notebook | Experiment | Runs (one after another in one session) | What it answers | Expected time (T4) |
|---|---|---|---|---|
| `notebooks/stage1_A_litefracnet.ipynb` | **1a. LiteFracNet re-implementation** (Chen, Wang & Lu 2026), from scratch, 300 epochs — the same recipe as our from-scratch YOLO11n baseline | `LFN_litefracnet_scratch` seeds 0, 1, 2 | Does LiteFracNet's reported 93.46 mAP50 reproduce under our protocol? Gives a fair, same-protocol state-of-the-art row for the paper | about 5.5–6 h (about 1.7–2 h per seed) |
| `notebooks/stage1_B_ecr_confirm.ipynb` | **1b. ECR-Frac confirmation** (evidence-conditioned region/context consistency), COCO-pretrained, 200 epochs | `ECR_M_ecr_frac` seed 3, `B2_yolo11n_flat` seed 3, `ECR_M_ecr_frac` seed 4, `B2_yolo11n_flat` seed 4 (pairs, so a pair is complete even if the session ends early) | Is ECR-Frac's +1.0 mAP50 / +0.8 mAP50-95 (3 seeds) real? With seeds 0–4 we have 5 paired seeds | about 4–4.5 h |
| `notebooks/stage1_C_cv_baseline.ipynb` | **1c. Grouped 5-fold cross-validation of the baseline** YOLO11n (COCO-pretrained, 200 epochs) | `B2_yolo11n_flat` seed 0, folds 0–4 | The reference for every later module decision: each fold validates on about 310 images instead of 128 | about 3–3.5 h |

Why the cross-validation uses the COCO-pretrained baseline: ECR-Frac, the most likely core of the method, lives in the
pretrained regime, and the fracture-prior pretraining (generalisation module) replaces COCO weights in the same regime.
A from-scratch cross-validation can be added later by changing one word in cell 1 (`B2_yolo11n_flat` →
`B2_yolo11n_scratch`).

## 2. Rules fixed now, before any result (from notes/21, Part 6)

| Experiment | Rule |
|---|---|
| 1a LiteFracNet | "Reproduced" if the 3-seed mean is ≥ 92.5 mAP50 on the official validation split. Either way it becomes the same-protocol SOTA row, compared with our 5-run from-scratch YOLO11n (90.8 / 50.4) |
| 1b ECR-Frac | "Confirmed" if, over seeds 0–4, the paired mean gain over the same-seed pretrained YOLO11n is ≥ +0.8 mAP50 **and** ≥ +0.5 mAP50-95, with mAP50 positive in at least 4 of 5 seeds |
| 1c Cross-validation | No pass/fail; it fixes the baseline's mean and spread per fold, used for every later module rule |

What happens next: ECR-Frac confirmed → integrated method on ECR-Frac + fracture-prior pretraining (Stage 2).
LiteFracNet reproduced → our training components are added on its neck and compared with it. Neither → the
generalisation-centred paper (option A), with these results as evidence.

## 3. LiteFracNet re-implementation: what is from the paper and what is assumed

The authors released no code (Data Availability: "Data sharing is not applicable"). We follow the equations of
Sections 3.3–3.6 and the wiring of **Figure 2** (read from the published figure). Code: `src/litefracnet/`, model file
`configs/models/litefracnet.yaml`, config `configs/LFN_litefracnet_scratch.yaml` (differs from `B2_yolo11n_scratch` only
in the model).

**From the paper (Figure 2 and equations):**
* Backbone = YOLO11n layout with every C3k2 replaced by C3-CFormer (4 in the backbone) and C2PSA replaced by C2Mona;
  SPPF kept.
* OFPN neck = YOLO11n's top-down/bottom-up neck with every Concat replaced by MFM (modulation fusion, Eqs. 20–23) and
  every C3k2 by C3-CFormer; the stride-4 backbone feature goes through SPDConv (Eq. 17) into the stride-8 fusion, which
  is followed by OmniKernel fusion (31 × 31, 1 × 31, 31 × 1 depth-wise kernels; frequency-channel attention Eqs. 18–19;
  frequency-spatial attention).
* FED-Head on P3–P5: per-level 1 × 1 conv + GroupNorm, one shared 3 × 3 conv + GroupNorm, shared classification and
  regression convs, a learnable scale per level on the regression output (Eqs. 24–27).
* C3-CFormer block: Eqs. 1–4 (separable-convolution token mixer + convolutional GLU with 3 × 3 depth-wise gate,
  residual scaling). C2Mona: Eqs. 5–16 (Mona: scaled LayerNorm, down-projection, depth-wise 3/5/7 average, 1 × 1 conv,
  GELU, up-projection, residuals).

**Assumptions (the paper does not give the value; we take the cited source block's default):**

| Item | Our choice | Source of the choice |
|---|---|---|
| ConvFormer token mixer | 1 × 1 expand ×2, StarReLU, 7 × 7 depth-wise, 1 × 1 project; LayerNorm | MetaFormer (Yu et al., TPAMI 2024) defaults |
| CGLU hidden width | 2/3 × 4 × channels | TransNeXt convolutional GLU rule, MetaFormer MLP ratio 4 |
| Residual scaling β | learnable per channel, initial 1 | MetaFormer res-scale |
| Mona down-projection | channels / 2; S1 initial 1e-6, S2 initial 1 | Mona (Yin et al., CVPR 2025) initial values |
| SPDConv convolution | 3 × 3 | SPD-Conv paper |
| OmniKernel channel share | one quarter of the channels through OmniKernel, the rest identity | OKNet-in-YOLO practice; matches "split into two paths" |
| MFM | per-channel softmax over inputs, reduction 8 | SK-style fusion described by Eqs. 20–23 |
| FED-Head width | 64 channels, GroupNorm 16 groups, SiLU | chosen so the total size matches the paper |
| FFT | computed in float32 inside mixed-precision training | needed on T4 for 80 × 80 maps |

**Size check:** 2.40 M parameters and 7.9 GFLOPs at 640 px (paper: 2.41 M, 8.1 GFLOPs; our YOLO11n: 2.59 M, 6.4 —
the paper reports 2.58 M, 6.3). The close match supports the reconstruction but does not prove it is identical; the
paper will call it "our re-implementation from the published description".

## 4. Step-wise Kaggle guide

**Step 0 — once, before the three notebooks.** Nothing to upload: all three use only the datasets you already have on
Kaggle (`nithoukhan2/hbfmid`, `nithoukhan/fracatlasfigshare`). The code is pulled from GitHub inside each notebook.

**Step 1 — create notebook A (LiteFracNet).**
1. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook* → upload `notebooks/stage1_A_litefracnet.ipynb`
   from the repository (or from GitHub: `https://github.com/nithoukhan1/multi-modal/tree/main/notebooks`).
2. Right panel → *Add Input* → add `nithoukhan2/hbfmid` and `nithoukhan/fracatlasfigshare`.
3. *Settings* → *Accelerator* → **GPU T4 x1**; *Internet* → **On**.
4. Do not change any cell. Click **Save Version** → **Save & Run All (Commit)** → *Save*.
   *Why commit mode:* the run continues after you close the browser, and the Output is kept.

**Step 2 — create notebook B (ECR-Frac confirmation)** exactly as Step 1 with `stage1_B_ecr_confirm.ipynb`.

**Step 3 — create notebook C (cross-validation)** exactly as Step 1 with `stage1_C_cv_baseline.ipynb`.

All three can run at the same time if your Kaggle account allows parallel GPU sessions. If Kaggle refuses a third
session, start it when the first one finishes. Weekly GPU quota needed in total: about 13–14 GPU-hours (Kaggle gives 30 per week).

Each notebook watches the 12-hour session limit: before each run it checks whether the run can still finish in time
and skips it if not. The summary cell then lists the skipped runs, and only those need a second session.

**Step 4 — while they run.** Each notebook first checks the GPU, the data, the code (unit tests) and, for notebook A,
that the LiteFracNet model builds. If one of these checks fails, it stops within a few minutes. Open the version's log
and send me the last red error lines.

**Step 5 — when each finishes.** Open the version → *Output* tab → download every `<RUN_ID>_report.zip`:
* A: `LFN_litefracnet_scratch_s0_report.zip`, `_s1_`, `_s2_` (3 files)
* B: `ECR_M_ecr_frac_s3_report.zip`, `ECR_M_ecr_frac_s4_report.zip`, `B2_yolo11n_flat_s3_report.zip`,
  `B2_yolo11n_flat_s4_report.zip` (4 files)
* C: `B2_yolo11n_flat_s0_f0_report.zip` … `_f4_report.zip` (5 files)

Put them in `multi-modal\results\` and tell me. Keep the notebook versions (their `weights/` folders hold the trained
models, needed later for the test-set evaluation).

**Step 6 — what I do with them.** Check integrity (commit, seed, config, GPU), compute the Stage 1 decisions with the
rules in section 2, and write report S18 with the next step.

## 5. Checks done before release (2026-12-08)

* Unit tests: 103 pass (6 new for LiteFracNet: size, gradients to every module, MFM, SPDConv, OmniKernel FFT under
  mixed precision, config differs from the baseline only in the model).
* 30-epoch local check of LiteFracNet: trains under mixed precision and learns at the same pace as YOLO11n.
* 1-epoch dry run of all three notebooks end to end (training, validation, robustness, FracAtlas, report zip,
  weights): A, B and C all finished without error.
* The ECR-Frac code path is unchanged since the 3-seed runs (only additions in `train.py`).
