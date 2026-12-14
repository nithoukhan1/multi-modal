"""95 % confidence intervals for the final test comparisons: bootstrap over the 64 test images and over the seeds.

Every resample draws the same images for all models, and the same seeds where both models have them (paired); mAP50-95 is
averaged over the classes present in the resample and over the degradation conditions.
Usage: python scripts/final_test_bootstrap.py [--n 2000]
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

D = Path("experiments/results/final_test/matches")
FULL = "ECR-Frac + fracture prior (full model)"
X = np.linspace(0, 1, 101)


def prepare(run):
    """Predictions of each condition, sorted by confidence per class."""
    z = np.load(D / f"{run}.npz")
    out = []
    for k in range(len(z["conds"])):
        o = np.argsort(-z[f"conf{k}"], kind="stable")
        c, i, t = z[f"cls{k}"][o], z[f"img{k}"][o], z[f"tp{k}"][o]
        out.append({int(q): (i[c == q], t[c == q].astype(float)) for q in np.unique(c)})
    return [str(x) for x in z["conds"]], out


def ap_weighted(cond, w, ngt):
    """Per-IoU AP averaged over the classes present; w = how often each image was drawn (Ultralytics' 101-point AP)."""
    aps = []
    for c, n in ngt.items():
        if n == 0:
            continue
        ap = np.zeros(10)
        if c in cond:
            img, tp = cond[c]
            wi = w[img]
            tpc, fpc = np.cumsum(tp * wi[:, None], 0), np.cumsum((1 - tp) * wi[:, None], 0)
            rec, den = tpc / n, tpc + fpc
            pre = np.divide(tpc, den, out=np.zeros_like(tpc), where=den > 0)
            env = np.vstack([np.maximum.accumulate(pre[::-1], 0)[::-1], np.zeros(10)])  # zero past the highest recall
            for j in range(10):
                ap[j] = env[np.searchsorted(rec[:, j], X), j].mean()
        aps.append(ap)
    return np.mean(aps, 0)


def work(args):
    run, W = args
    g = np.load(D / "gt.npz")
    names, conds = prepare(run)
    res = np.zeros((len(W), 4))  # mAP50, mAP50-95, degraded seen, degraded unseen
    grp = [n.split("/")[0] for n in names]
    for b, w in enumerate(W):
        ngt = {int(c): float(w[g["img"][g["cls"] == c]].sum()) for c in np.unique(g["cls"])}
        a = np.array([ap_weighted(c, w, ngt) for c in conds])
        res[b] = [a[0, 0], a[0].mean(), *(a[[i for i, q in enumerate(grp) if q == s]].mean() for s in ("seen", "unseen"))]
    return run, 100 * res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    rng = np.random.default_rng(2026)
    n_img = 64
    W = np.vstack([np.ones(n_img), rng.multinomial(n_img, np.full(n_img, 1 / n_img), size=a.n)])  # row 0 = real test set
    frozen = json.loads(Path("experiments/final_test/frozen_models.json").read_text())
    with ProcessPoolExecutor(a.workers) as ex:
        R = dict(ex.map(work, [(e["run"], W) for e in frozen]))
    worst = 0.0
    for e in frozen:
        k = json.loads((D.parent / f"{e['run']}.json").read_text())
        ref = [k["own_evaluator"]["mAP50"], k["own_evaluator"]["mAP50_95"], k["degradation"]["seen_mean_mAP50_95"],
               k["degradation"]["unseen_mean_mAP50_95"]]
        worst = max(worst, float(np.abs(R[e["run"]][0] - 100 * np.array(ref)).max()))
    print(f"largest difference to the Kaggle scores: {worst:.3f} points")
    M = {}
    for e in frozen:
        M.setdefault(e["model"], []).append(R[e["run"]])
    M = {k: np.stack(v) for k, v in M.items()}  # seeds x resamples x measures
    out = {"check_points": worst, "n": a.n, "differences": {}}
    for k, v in M.items():
        if k == FULL:
            continue
        s = len(v)
        d = M[FULL][:s] - v
        pick = rng.integers(0, s, size=(a.n, s))
        boot = np.stack([d[pick[b], b + 1].mean(0) for b in range(a.n)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        out["differences"][k] = [{"diff": float(x), "lo": float(y), "hi": float(z)} for x, y, z in zip(d[:, 0].mean(0), lo, hi)]
        print(f"{k:50s}", "  ".join(f"{x:+6.2f} [{y:+.1f}, {z:+.1f}]" for x, y, z in zip(d[:, 0].mean(0), lo, hi)), flush=True)
    (D.parent / "bootstrap.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
