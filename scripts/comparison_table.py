"""Same-settings comparison on the official split (S24): mean +/- SD per model and tests paired by seed of both our models against each
baseline (Holm-adjusted over the five baselines).

Accuracy = Ultralytics validation of the best checkpoint (val_metrics.json), robustness = robust_val.json,
FracAtlas = eval_fracatlas.json (zero-shot, class-agnostic fracture AP50).
Usage: python scripts/comparison_table.py [--out experiments/S24_comparison_table.generated.md]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

R = Path("experiments/results")
M = ["mAP50", "mAP50-95", "Seen-type degradation", "Unseen-type degradation", "FracAtlas AP50"]
MODELS = [  # label, run prefix, seeds
    ("YOLOv8n", "B1_yolov8n_flat", 5), ("YOLOv10n", "B4_yolov10n_flat", 5), ("YOLO11n", "B2_yolo11n_flat", 5),
    ("YOLO12n", "B5_yolo12n_flat", 5), ("RT-DETR-L", "B6_rtdetr_l", 3),
    ("LiteFracNet, our re-implementation, from scratch", "LFN_litefracnet_scratch", 3),
    ("YOLO11n + corruption augmentation (ECR-B01)", "ECR_B01_yolo11n_corruptaug", 5),
    ("ECR-Frac (ours)", "ECR_M_ecr_frac", 5), ("ECR-Frac + degradation predictor (ECR-D)", "ECR_D_ecr_frac_degpred", 5),
    ("Fracture-prior start + corruption augmentation (FP_B01)", "FP_B01_yolo11n_corruptaug_fprior", 5),
    ("Fracture-prior start + uniform consistency (FP_B03)", "FP_B03_uniform_consistency_fprior", 5),
    ("ECR-Frac + fracture-prior start (ECR-FP)", "ECR_FP_ecr_frac_fprior", 5),
    ("YOLO11n, 960 px", "B2_yolo11n_flat_img960", 3), ("ECR-Frac, 960 px", "ECR_M_ecr_frac_img960", 3)]


def j(p):
    return json.loads(p.read_text()) if p.exists() else None


def row(run):
    d = R / run
    v, r, f = j(d / "val_metrics.json"), j(d / "robust_val.json"), j(d / "eval_fracatlas.json")
    out = [v["mAP50"], v["mAP50_95"], r and r["seen_mean_mAP50_95"], r and r["unseen_mean_mAP50_95"],
           f and f["fracture_agnostic"]["mAP50"]]
    return [np.nan if x is None else 100 * x for x in out]


def collect():
    return {lab: np.array([row(f"{p}_s{s}") for s in range(n)]) for lab, p, n in MODELS}


def paired(a, b):
    """Mean of a - b over common seeds, seeds where a is higher, n, two-sided paired t-test p-value."""
    n = min(len(a), len(b))
    d = (a[:n] - b[:n])[~np.isnan(a[:n] - b[:n])]
    return d.mean(), int((d > 0).sum()), len(d), stats.ttest_1samp(d, 0).pvalue


def holm(p):
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/S24_comparison_table.generated.md")
    a = ap.parse_args()
    D = collect()
    L = ["| Model | Seeds | " + " | ".join(M) + " |", "|---" * (len(M) + 2) + "|"]
    for lab, x in D.items():
        L.append(f"| {lab} | {len(x)} | " + " | ".join(f"{np.nanmean(c):.2f} ± {np.nanstd(c, ddof=1):.2f}" for c in x.T) + " |")
    base = ["YOLOv8n", "YOLOv10n", "YOLO11n", "YOLO12n", "RT-DETR-L"]
    for our in ("ECR-Frac (ours)", "ECR-Frac + fracture-prior start (ECR-FP)"):
        T = {b: [paired(D[our][:, k], D[b][:, k]) for k in range(len(M))] for b in base}
        H = {k: holm(np.array([T[b][k][3] for b in base])) for k in range(len(M))}
        L += ["", f"{our} minus baseline: mean (seeds in favour; p; Holm-adjusted p)", "",
              "| Baseline | " + " | ".join(M) + " |", "|---" * (len(M) + 1) + "|"]
        for i, b in enumerate(base):
            L.append(f"| {b} | " + " | ".join(f"{m:+.2f} ({w}/{n}; {p:.3f}; {H[k][i]:.3f})"
                                              for k, (m, w, n, p) in enumerate(T[b])) + " |")
    L += ["", "960 px confirmation, paired by seed", "", "| Comparison | " + " | ".join(M) + " |", "|---" * (len(M) + 1) + "|"]
    for lab, x, y in (("ECR-Frac 960 − ECR-Frac 640", "ECR-Frac, 960 px", "ECR-Frac (ours)"),
                      ("YOLO11n 960 − YOLO11n 640", "YOLO11n, 960 px", "YOLO11n"),
                      ("ECR-Frac 960 − YOLO11n 960", "ECR-Frac, 960 px", "YOLO11n, 960 px")):
        L.append(f"| {lab} | " + " | ".join("{:+.2f} ({}/{}; {:.3f})".format(*paired(D[x][:, k], D[y][:, k])) for k in range(len(M))) + " |")
    t = "\n".join(L) + "\n"
    Path(a.out).write_text(t, encoding="utf-8", newline="\n")
    print(t)


if __name__ == "__main__":
    main()
