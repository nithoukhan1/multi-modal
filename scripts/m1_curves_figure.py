"""Figure for S15: validation mAP50 and mAP50-95 per epoch, baseline YOLO11n vs FracPrior-YOLO M1 (mean of runs, band = range)."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("experiments/results")
GROUPS = [("Baseline YOLO11n (5 runs)", "#f47230",
           [f"B2_yolo11n_scratch_s{i}" for i in range(3)] + [f"EDGE_none_yolo11n_scratch_s{i}" for i in range(2)]),
          ("M1 fracture-prior pretraining (3 runs)", "#257de0", [f"FP_M1_yolo11n_scratch_s{i}" for i in range(3)])]


def curves(runs, col):
    out = []
    for r in runs:
        d = pd.read_csv(R / r / "train_results.csv")
        d.columns = [c.strip() for c in d.columns]
        out.append(d[col].rolling(5, min_periods=1).mean().values * 100)
    return np.array(out)


ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, col, name in ((axes[0], "metrics/mAP50(B)", "mAP50"), (axes[1], "metrics/mAP50-95(B)", "mAP50-95")):
    ends = []
    for label, color, runs in GROUPS:
        c = curves(runs, col)
        x = np.arange(1, c.shape[1] + 1)
        ax.fill_between(x, c.min(0), c.max(0), color=color, alpha=0.15, lw=0)
        ax.plot(x, c.mean(0), color=color, lw=2)
        ends.append([c.mean(0)[-1], label.split(" (")[0].replace(" fracture-prior pretraining", "")])
    if abs(ends[0][0] - ends[1][0]) < 3:  # keep the two end labels apart
        lo, hi = sorted(range(2), key=lambda i: ends[i][0])
        mid = (ends[0][0] + ends[1][0]) / 2
        ends[lo][0], ends[hi][0] = mid - 1.8, mid + 1.8
    for y, t in ends:
        ax.text(x[-1] + 4, y, t, color=ink, fontsize=9, va="center")
    ax.set_title(f"HBFMID validation {name} (5-epoch moving average)", loc="left", fontsize=11, color=ink)
    ax.set_xlabel("epoch", color=ink2)
    ax.set_xlim(0, 370)
    ax.grid(color=grid, lw=0.8)
    ax.tick_params(colors=ink2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
axes[0].set_ylim(40, 95)
axes[1].set_ylim(15, 55)
handles = [plt.Line2D([], [], color=c, lw=2) for _, c, _ in GROUPS]
fig.legend(handles, [g[0] for g in GROUPS], loc="upper center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("experiments/figures/m1_training_curves.png", dpi=160)
print("written experiments/figures/m1_training_curves.png")
