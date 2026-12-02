# 09 — Which direction next? Deep analysis of options A, B and C

**Date:** 2026-12-02 · Codes: `docs/GLOSSARY.md` · Evidence: `experiments/S2…S6_*.md`, `experiments/fracatlas_scale/`

---

## 1. What "novelty" means (and how reviewers judge it)

A research contribution can be new in four different ways:

| Type of novelty | What is new | Example | Typical venue level |
|---|---|---|---|
| **Methodological** | A new algorithm, architecture or loss | MF-YOLO (morphology-factorized head), ECR-Frac (region/context consistency) | Needs clear, statistically solid gains over strong baselines; required by top venues, welcome everywhere |
| **Problem / application** | A known method used on a new problem or setting, giving new insight | Degradation-aware training applied to fracture radiographs for the first time | Common in Q2–Q4 applied journals |
| **Empirical / analytical** | New, reliable findings from controlled experiments: failure modes, what works and what does not, benchmarks and protocols | "YOLO fracture detectors lose 60% of recall under mild noise; simple augmentation fixes seen corruptions but not unseen ones" | Accepted in Q1–Q4 journals when rigorous (multi-seed, controls, statistics) |
| **Resource** | A new dataset, benchmark or open tool | A corruption benchmark protocol for HBFMID with code | Often combined with empirical novelty |

Reviewers ask four questions: **(1) Is it really new?** (literature check) **(2) Is it non-trivial?** **(3) Is the evidence convincing?** (controls, repeated runs, statistics, no test-set tuning) **(4) Does it matter?** (useful for practice or research). A claim is "novel" only if (1) holds *and* the evidence (3) supports it. Our two method ideas passed (1) and (2) but failed (3): they did not beat strong baselines, so they cannot be published as methods.

## 2. Option A — Robustness benchmark and analysis paper

### 2.1 What type of article
An **original research article of the evaluation/benchmark type** (empirical + resource novelty), not a "new method" article.

**Working title:** *How robust are YOLO-based fracture detectors to radiographic image degradation? A controlled multi-seed benchmark and evidence analysis on HBFMID*

### 2.2 Contributions (each backed by data we already have or can finish in ~1 week)
1. **A corruption-robustness benchmark for HBFMID**: 4 corruption families used in training + 3 held-out families, 3 strengths, fixed seeds, open code.
2. **Evidence analysis of where detectors look**: corrupting only the fracture region (4.6% of the image) removes up to half of the detections; a same-size random patch does nothing; context also matters (training-free, 3 seeds).
3. **Controlled comparison of training strategies** (3 seeds each, paired statistics): plain training; standard corruption augmentation (keeps 96% of clean accuracy on seen and 82% on held-out corruptions); uniform consistency; region-conditioned consistency (ECR-Frac); label-structure head (MF-YOLO); optionally a degradation-predictor head (Gu & Chen 2026 style).
4. **Reliability findings**: seed-to-seed spread (±0.01 mAP50-95 clean, ±0.03 under corruption) means single-run gains of 1–2 points on HBFMID are not interpretable; recommendations for reporting.
5. **Generalization limit**: zero-shot transfer to FracAtlas fails for all strategies (AP50 0.05–0.08; scaling inference to 1280 px only raises it to 0.096), so HBFMID-trained detectors should not be expected to work on other sources.

### 2.3 Is it publishable, and at what level? (verified precedent)
* **Direct precedent:** Xue et al. (2026), *Robustness evaluation of YOLO-based fracture detection in low-quality radiographs*, **Scientific Reports** (we read the full text). It is an evaluation study (CLAHE, resolution, P2 head, 3 seeds, institutional cohort) whose main conclusions are partly negative ("P2 provided no consistent benefit"). Public aggregators list Scientific Reports with JIF ≈ 4.9 (2025 JCR) and Q1 in Multidisciplinary Sciences; **this must be confirmed in Clarivate JCR**.
* **Second precedent:** *Effects of Image Degradation on Deep Neural Network Classification of Scaphoid Fracture Radiographs* (JMIR Medical Informatics, 2026) — a degradation-analysis study published in a medical-informatics journal.
* **Corruption benchmarks in medical imaging** are an accepted genre (MedMNIST-C, MICCAI workshop 2024; MediMeta-C, 2025), but none covers fracture **detection** on radiographs — our benchmark fills that gap.
* **Realistic level:** Q3/Q4 is realistic; Q2 is possible if the study is complete (3 seeds for every strategy, clean statistics, open code). Candidate journals (verify quartile in JCR before choosing): *Journal of Imaging Informatics in Medicine* (publisher page: JIF 3.1, 2025), *BMC Medical Imaging* (aggregators: JIF ~2.9–3.9, Q2; conflicting), *Diagnostics* (SJR Q2; JCR quartile not confirmed), *Scientific Reports* (stretch).
* **Main reviewer risk:** "no new method". Answer: the paper's novelty is empirical and resource-based, stated plainly; the two method attempts are reported as rigorously tested negative results, which strengthens the reliability message.

### 2.4 Cost
4 more runs (ECR-B03 uniform consistency and ECR-M ECR-Frac, seeds 1–2, ~5 GPU-h), optionally 3 runs of the degradation-predictor head (~2.5 GPU-h), robustness evaluation of the existing YOLOv8n/YOLO11s baselines, one final test-set evaluation, then ~3 weeks of writing.

## 3. Option B — Degradation-type predictor (from Gu & Chen 2026)

**What it does:** during training only, a small extra branch reads the detector's neck features and predicts which corruption was applied to the training image and how strong it was (blur strength, noise level, …). Its error is added to the loss, so the backbone learns features that "know" the image is degraded. The branch is deleted after training; the deployed detector is a plain YOLO11n with zero extra cost. In Gu & Chen's paper this "degradation predictor" alone raised AP from 39.3 to 45.1 on degraded indoor images (their full method, which also adds a GAN restoration branch, reached 52.2).

**Why someone would choose it:** cheap (~1 day of coding, ~45 min per run), and it targets exactly our remaining gap (held-out corruptions).

**Why it is not a good main direction:** the mechanism is Gu & Chen's, so at best it is *application novelty*; our strong augmentation baseline (ECR-B01) already includes the same training corruptions, so the gain may be small; and a positive result would still need 3 seeds.

**Best use:** include it **inside Option A** as one more evaluated strategy (it makes the comparison more complete and up to date), not as a separate paper.

## 4. Option C — A new method idea

### 4.1 Candidate C1 (best-grounded): single-source domain generalization for fracture detection
* **Where it comes from:** our data — HBFMID-trained detectors collapse on FracAtlas (AP50 0.07) — and the literature: cross-dataset failure is named as a recurring problem in fracture-AI reviews; single-source domain generalization exists for mammography detection (e.g. single-domain generalized breast-tumour detection, J. Image & Graphics 2024; multi-centre mammography domain-generalization study, 2022) and for segmentation (causality-inspired augmentation, IEEE TMI 2022), but **we found no single-source domain-generalization method for fracture detection**.
* **Quick feasibility test we just ran (no training):** matching FracAtlas's smaller fractures by inferring at 1280 px raises zero-shot AP50 only from 0.070 to 0.096. So the gap is mainly appearance and labelling style, not scale — a hard gap.
* **Chances:** low to moderate. A method might double zero-shot AP (e.g. 0.07 → 0.15), but absolute numbers stay low and reviewers may question clinical value. 2–4 weeks before the first verdict.

### 4.2 Candidate C2: any method evaluated on a larger second dataset (e.g. GRAZPEDWRI-DX, 20,327 images)
* **Why:** HBFMID alone cannot show gains below ~2 points; a large dataset reduces noise.
* **Chances:** moderate, but expensive (each run ~6–8× longer on Kaggle) and we would still need a method idea that beats strong baselines — the same hurdle that MF-YOLO and ECR-Frac failed.

### 4.3 Verdict on C
Both candidates are literature-grounded but have **lower chances and higher cost** than A within your timeline.

## 5. Recommendation

**Choose Option A, and fold Option B into it as an extra evaluated strategy.**

Reasons, in order:
1. It is the only option whose main claims are **already supported by our data** (3-seed results, pre-registered gates, controls).
2. A closely comparable evaluation paper was published in 2026 in Scientific Reports, showing journals accept this type of work.
3. It turns the two negative method results into useful, publishable evidence instead of discarding them.
4. Cost is about 1 week of Kaggle runs plus writing, versus weeks of uncertain method development for C.

**Honest limit:** this is an empirical/benchmark paper, not a new-method paper. If your PhD rules require a *new method*, tell me, and we would go to C2 (larger second dataset) with a new idea.

## 6. Next steps if you choose A
1. Me: implement the degradation-predictor head (Option B as a strategy) and an evaluation-only notebook mode for existing weights.
2. You: run 4–7 Kaggle runs (ECR-B03 and ECR-M seeds 1–2; degradation-predictor seeds 0–2).
3. Me: complete tables/figures, statistics, then one final test-set evaluation of all frozen models.
4. Me: draft the manuscript; you: verify the target journal's JCR quartile in Web of Science (university access) and your PhD regulations.
