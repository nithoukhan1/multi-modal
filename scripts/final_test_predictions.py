"""Per-image matches of the frozen models on clean and degraded test images (for confidence intervals over images).

Same weights, same fixed corruptions as the one-time Kaggle run; nothing is selected or changed. For every model and
condition the file keeps, per prediction: image index, class, confidence, true-positive flags at 10 IoU levels.
Usage: python scripts/final_test_predictions.py --weights results/final_test_weights --root "../Bone Fractures Detection"
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ecr_frac.corruptions import SEEN, SEVERITIES, UNSEEN
from ecr_frac.diagnostics import apply, load_items, predict
from mf_yolo.data import find_hbfmid
from mf_yolo.evaluate import evaluate_rows, match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="experiments/results/final_test/matches")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    from ultralytics import YOLO
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(find_hbfmid(a.root), "test")
    conds = [("clean", None, None)] + [(f"{g}/{f}/{s}", f, lv) for g, fam in (("seen", SEEN), ("unseen", UNSEEN))
                                       for f, levels in fam.items() for s, lv in zip(SEVERITIES, levels)]
    arrays = {}
    for name, fam, lvl in conds:  # identical images for every model (fixed seed per condition, as in evaluate_condition)
        rng = np.random.default_rng(0)
        arrays[name] = [it["img"] if fam is None else apply(it, fam, lvl, "whole", rng) for it in items]
    np.savez(out / "gt.npz", img=np.concatenate([np.full(len(it["gt_cls"]), i) for i, it in enumerate(items)]),
             cls=np.concatenate([it["gt_cls"] for it in items]))
    for e in json.loads(Path("experiments/final_test/frozen_models.json").read_text()):
        f = out / f"{e['run']}.npz"
        if f.exists():
            continue
        model, d, m = YOLO(str(Path(a.weights) / f"{e['run']}_best.pt")), {}, {}
        for k, (name, _, _) in enumerate(conds):
            rows = []
            for i in range(0, len(items), 16):
                for it, (c, b, s) in zip(items[i:i + 16], predict(model, arrays[name][i:i + 16], a.device)):
                    rows.append({"cls": c, "box": b, "conf": s, "gt_cls": it["gt_cls"], "gt_box": it["gt_box"]})
            m[name] = evaluate_rows(rows)["mAP50_95"]
            d[f"img{k}"] = np.concatenate([np.full(len(r["cls"]), i, np.int16) for i, r in enumerate(rows)])
            d[f"cls{k}"] = np.concatenate([r["cls"] for r in rows]).astype(np.int8)
            d[f"conf{k}"] = np.concatenate([r["conf"] for r in rows]).astype(np.float32)
            d[f"tp{k}"] = np.concatenate([match(r["cls"], r["box"], r["gt_cls"], r["gt_box"]) for r in rows])
        kag = json.loads(Path(f"experiments/results/final_test/{e['run']}.json").read_text())
        dif = max(abs(m[f"{g}/{c}"] - v["mAP50_95"]) for g in ("seen", "unseen") for c, v in kag["degradation"][g].items())
        np.savez_compressed(f, conds=np.array([c[0] for c in conds]), **d)
        print(f"DONE {e['run']} clean {m['clean']:.4f} (Kaggle {kag['own_evaluator']['mAP50_95']:.4f}) "
              f"largest difference on degraded images {dif:.4f}", flush=True)


if __name__ == "__main__":
    main()
