"""Every HBFMID validation result in one table + one strip chart (best checkpoint, official 128-image validation)."""
import json
from pathlib import Path

import numpy as np

R = Path("experiments/results")


def val(run):
    d = R / run
    if (d / "val_metrics.json").exists():
        j = json.loads((d / "val_metrics.json").read_text())
        return j["mAP50"], j["mAP50_95"]
    j = json.loads((d / "val_from_log.json").read_text())["best_fitness"]
    return j["mAP50"], j["mAP50_95"]


SCR = "_yolo11n_scratch"
# (track, label, [runs]) ; label carries the full name
ROWS = [
 ("scratch", "Baseline: YOLO11n (B2, standard code)", [f"B2{SCR}_s{i}" for i in range(3)]),
 ("scratch", "Baseline: YOLO11n, our code with all modules off (control)", [f"EDGE_none{SCR}_s{i}" for i in range(2)]),
 ("scratch", "MF-YOLO (morphology-factorized head)", [f"M1_mf{SCR}_s{i}" for i in range(3)]),
 ("scratch", "FracEvi-YOLO A (orientation-selective strip-kernel block)", [f"FE_A{SCR}_s0"]),
 ("scratch", "FracEvi-YOLO D (fracture evidence head)", [f"FE_D{SCR}_s{i}" for i in range(2)]),
 ("scratch", "FracEvi-YOLO B+D (evidence-guided gated fusion + evidence head)", [f"FE_BD{SCR}_s{i}" for i in range(2)]),
 ("scratch", "FracEvi-YOLO C (distribution-guided box-quality head)", [f"FE_C{SCR}_s{i}" for i in range(2)]),
 ("scratch", "FracEvi-YOLO full (A+B+C+D)", [f"FE_full{SCR}_s0"]),
 ("scratch", "FracEdge-YOLO v1 M1+M2 (wavelet downsampling + detail injection)", [f"EDGE_M12{SCR}_s0"]),
 ("scratch", "FracEdge-YOLO v1 M4 (high-precision box loss)", [f"EDGE_M4{SCR}_s0"]),
 ("scratch", "FracEdge-YOLO v1 M3+M4 (border refinement head + box loss)", [f"EDGE_M34{SCR}_s0"]),
 ("scratch", "FracEdge-YOLO v1 full (M1+M2+M3+M4)", [f"EDGE_full{SCR}_s0"]),
 ("scratch", "FracEdge-YOLO v2 M3 (border refinement head)", [f"EDGE2_M3{SCR}_s0"]),
 ("scratch", "FracEdge-YOLO v2 M4 (high-precision box loss)", [f"EDGE2_M4{SCR}_s0"]),
 ("scratch", "FracEdge-YOLO v2 M3+M4 (border refinement head + box loss)", [f"EDGE2_M34{SCR}_s{i}" for i in range(2)]),
 ("scratch", "FracEdge-YOLO v2 full (M1+M2+M3+M4)", [f"EDGE2_full{SCR}_s{i}" for i in range(2)]),
 ("scratch", "FracPrior-YOLO M1 (fracture-prior pretraining on GRAZPEDWRI-DX)", [f"FP_M1_yolo11n_scratch_s{i}" for i in range(3)]),
 ("scratch", "FracPrior-YOLO M1b (fracture-prior pretraining, fresh box branch)", [f"FP_M1b_yolo11n_scratch_s{i}" for i in range(3)]),
 ("scratch", "FracPrior-YOLO M1c (fracture-prior pretraining, box-style harmonisation)", [f"FP_M1c_yolo11n_scratch_s{i}" for i in range(3)]),
 ("scratch", "FracPrior-YOLO M2 (subtle-fracture scale path, stride-4 level)", [f"FP_M2_yolo11n_scratch_s{i}" for i in range(3)]),
 ("scratch", "FracPrior-YOLO M3 (noise-aware box learning)", [f"FP_M3_yolo11n_scratch_s{i}" for i in range(3)]),
 ("scratch", "Existing model: YOLOv8n", ["ARCH_yolov8n_scratch_s0"]),
 ("scratch", "Existing model: YOLOv10n", ["ARCH_yolov10n_scratch_s0"]),
 ("scratch", "Existing model: YOLO12n", ["ARCH_yolo12n_scratch_s0"]),
 ("scratch", "Existing model: YOLO26n", ["ARCH_yolo26n_scratch_s0"]),
 ("pre", "Baseline: YOLO11n (B2, COCO-pretrained)", [f"B2_yolo11n_flat_s{i}" for i in range(3)]),
 ("pre", "Existing model: YOLOv8n (B1)", ["B1_yolov8n_flat_s0"]),
 ("pre", "Existing model: YOLO11s (B3, larger)", ["B3_yolo11s_flat_s0"]),
 ("pre", "MF-YOLO (M1, morphology-factorized head)", [f"M1_mf_yolo11n_s{i}" for i in range(3)]),
 ("pre", "MF-YOLO without logit adjustment (A4)", ["A4_no_logit_adj_s0"]),
 ("pre", "MF-YOLO without auxiliary losses (A5)", ["A5_no_aux_s0"]),
 ("pre", "Random-grouping control (R1)", ["R1_random_grouping_s0"]),
 ("pre", "Plain head + auxiliary group classifier (H1)", ["H1_flat_aux_group_s0"]),
 ("pre", "WordTree-style hierarchy control (W1)", ["W1_wordtree_style_s0"]),
 ("pre", "ECR-B01 (corruption augmentation)", [f"ECR_B01_yolo11n_corruptaug_s{i}" for i in range(3)]),
 ("pre", "ECR-B03 (uniform consistency)", [f"ECR_B03_uniform_consistency_s{i}" for i in range(3)]),
 ("pre", "ECR-B04 (degradation predictor)", [f"ECR_B04_degradation_predictor_s{i}" for i in range(3)]),
 ("pre", "ECR-M (ECR-Frac full: region/context-conditioned consistency)", [f"ECR_M_ecr_frac_s{i}" for i in range(3)]),
]


def main():
    pre_base = next(r for t, l, r in ROWS if l == "Baseline: YOLO11n (B2, COCO-pretrained)")
    base = {"scratch": ROWS[0][2] + ROWS[1][2], "pre": pre_base}
    bm = {k: np.mean([val(r) for r in v], 0) for k, v in base.items()}
    lines = {}
    plot = []
    for track, label, runs in ROWS:
        v = [val(r) for r in runs]
        seeds = [r.rsplit("_s", 1)[1] for r in runs]
        m = np.mean(v, 0)
        d = (m - bm[track]) * 100
        cell = " / ".join(f"s{s}: {a*100:.1f} / {b*100:.1f}" for s, (a, b) in zip(seeds, v))
        lines.setdefault(track, []).append(
            f"| {label} | {len(v)} | {cell} | **{m[0]*100:.1f} / {m[1]*100:.1f}** | {d[0]:+.1f} / {d[1]:+.1f} |")
        plot.append((track, label, v))
    hdr = "| Model (full name) | Runs | Each run: mAP50 / mAP50-95 | Mean | Δ vs baseline mean |\n|---|---|---|---|---|"
    out = ["## A. From scratch, 300 epochs (LiteFracNet protocol)",
           f"Baseline mean = 5 identical YOLO11n runs: {bm['scratch'][0]*100:.1f} / {bm['scratch'][1]*100:.1f}", "",
           hdr, *lines["scratch"], "",
           "## B. COCO-pretrained, 200 epochs (base-article style)",
           f"Baseline mean = 3 YOLO11n runs: {bm['pre'][0]*100:.1f} / {bm['pre'][1]*100:.1f}", "", hdr, *lines["pre"]]
    Path("experiments/S14_all_results_table.generated.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [p for p in plot if p[0] == "scratch"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 8.5), sharey=True)
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    for ax, k, name in ((axes[0], 0, "mAP50"), (axes[1], 1, "mAP50-95")):
        bvals = [val(r)[k] * 100 for r in base["scratch"]]
        ax.axvspan(min(bvals), max(bvals), color="#efefef", zorder=0)
        ax.axvline(np.mean(bvals), color=ink2, lw=1, ls="--", zorder=1)
        for i, (_, label, v) in enumerate(sel):
            xs = [a[k] * 100 for a in v]
            isb = label.startswith("Baseline")
            ax.scatter(xs, [i] * len(xs), s=46, color="#f47230" if isb else "#257de0", edgecolor="white",
                       linewidth=1.5, zorder=3)
        ax.set_title(f"{name} (each dot = one training run)", color=ink, fontsize=12, loc="left")
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.tick_params(colors=ink2)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    for x, t in ((90.03, "LiteFracNet paper,\nits YOLO11: 90.0"), (93.46, "LiteFracNet paper,\nits method: 93.5")):
        axes[0].axvline(x, color=ink, lw=1, ls=":", zorder=1)
        axes[0].text(x, -1.0, t, fontsize=8, color=ink, va="center", ha="center" if x > 91 else "right")
    axes[0].set_yticks(range(len(sel)))
    axes[0].set_yticklabels([p[1] for p in sel], fontsize=9, color=ink)
    axes[0].set_ylim(len(sel) - 0.5, -1.6)
    fig.text(0.01, 0.01, "Grey band: range of 5 runs of the identical YOLO11n (orange dots). Dashed line: their mean. "
             "Blue: our methods and other models. All from scratch, official 128-image validation set.",
             fontsize=9, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("experiments/figures/all_runs_vs_noise.png", dpi=160)


if __name__ == "__main__":
    main()
