"""One-time evaluation of the frozen models on the official HBFMID test split (protocol: S25 section 7, notes/30).

Step 1 finds the checkpoint of every run in experiments/final_test/frozen_models.json and re-computes its validation
score. If any checkpoint is missing or does not reproduce its recorded score, the script stops and the test split is not
read. Step 2 evaluates all models on the test split: Ultralytics mAP50 / mAP50-95, the project's own metrics, the
degradation benchmark, and raw predictions for confidence intervals.

Usage: python -m mf_yolo.final_test --search /kaggle/input --root "<Bone Fractures Detection>" --out <dir> [--check-only]
       --split valid --only RUN1,RUN2 = rehearsal on validation images (the test split is not touched)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import find_hbfmid, write_data_yaml

FROZEN = Path(__file__).resolve().parents[2] / "experiments" / "final_test" / "frozen_models.json"
TOL = 0.002  # 0.2 points; GPU rounding is far smaller, different seeds differ by more


def index_weights(search: list[str]) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for s in search:
        for p in sorted(Path(s).rglob("*_best.pt")):
            found.setdefault(p.name[: -len("_best.pt")], []).append(p)
    return found


def reproduces(entry: dict, m50: float, m95: float) -> bool:
    return abs(m50 - entry["val_mAP50"]) <= TOL and abs(m95 - entry["val_mAP50_95"]) <= TOL


def ultra_val(weights: Path, data: Path, split: str, out: Path, device) -> dict:
    from ultralytics import YOLO
    from .train import metrics_dict
    vm = YOLO(str(weights)).val(data=str(data), split=split, imgsz=640, batch=16, project=str(out), name="ultra",
                                exist_ok=True, plots=False, verbose=False, device=device)
    return metrics_dict(vm)


def check(frozen, found, data, out, device) -> tuple[dict, list[str]]:
    chosen, problems = {}, []
    for e in frozen:
        tried = []
        for p in found.get(e["run"], []):
            m = ultra_val(p, data, "val", out, device)
            if reproduces(e, m["mAP50"], m["mAP50_95"]):
                chosen[e["run"]] = p
                break
            tried.append(f"{p} gives {m['mAP50']:.4f} / {m['mAP50_95']:.4f}")
        if e["run"] in chosen:
            print("OK     ", e["run"], flush=True)
        else:
            why = "; ".join(tried) + f", recorded {e['val_mAP50']:.4f} / {e['val_mAP50_95']:.4f}" if tried else "file not found"
            problems.append(f"{e['run']}: {why}")
            print("PROBLEM", problems[-1], flush=True)
    return chosen, problems


def degradation(model, items, device) -> dict:
    from ecr_frac.corruptions import SEEN, SEVERITIES, UNSEEN
    from ecr_frac.diagnostics import evaluate_condition
    res = {"seen": {}, "unseen": {}}
    for group, fams in (("seen", SEEN), ("unseen", UNSEEN)):
        for fam, levels in fams.items():
            for sev, lvl in zip(SEVERITIES, levels):
                res[group][f"{fam}/{sev}"], _ = evaluate_condition(model, items, fam, lvl, "whole", 0.25, device)
        res[f"{group}_mean_mAP50_95"] = float(np.mean([x["mAP50_95"] for x in res[group].values()]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", nargs="+", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--only", default=None, help="comma-separated runs (rehearsal with --split valid only)")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.only and a.split == "test" and not a.check_only:
        raise SystemExit("--only is not allowed on the test split: all frozen models are evaluated together, once")
    from ultralytics import YOLO
    from ecr_frac.diagnostics import build_masks, load_items
    from .evaluate import evaluate_rows, hbfmid_items, run as predict_rows
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = find_hbfmid(a.root)
    data = write_data_yaml(root, out / "data.yaml")
    frozen = json.loads(FROZEN.read_text())
    if a.only:
        frozen = [e for e in frozen if e["run"] in a.only.split(",")]
    chosen, problems = check(frozen, index_weights(a.search), data, out, a.device)
    sha = {r: hashlib.sha256(p.read_bytes()).hexdigest() for r, p in chosen.items()}
    (out / "checkpoints.json").write_text(json.dumps({"sha256": sha, "problems": problems}, indent=1))
    if problems:
        raise SystemExit(f"STOPPED before the test split was read. {len(problems)} of {len(frozen)} checkpoints are not "
                         "usable:\n" + "\n".join(problems))
    print(f"all {len(frozen)} checkpoints reproduce their validation scores", flush=True)
    if a.check_only:
        return
    items = load_items(root, a.split)
    build_masks(items)
    for e in frozen:
        p = chosen[e["run"]]
        u = ultra_val(p, data, "val" if a.split == "valid" else "test", out, a.device)
        rows = predict_rows(p, hbfmid_items(a.split, root), device=a.device)
        res = {**e, "split": a.split, "sha256": sha[e["run"]], "n_images": len(rows), "ultralytics": u,
               "own_evaluator": evaluate_rows(rows), "degradation": degradation(YOLO(str(p)), items, a.device)}
        (out / f"{e['run']}.json").write_text(json.dumps(res, indent=1))
        np.savez_compressed(out / f"{e['run']}_predictions.npz",
                            img=np.concatenate([np.full(len(r["cls"]), i) for i, r in enumerate(rows)]),
                            cls=np.concatenate([r["cls"] for r in rows]), conf=np.concatenate([r["conf"] for r in rows]),
                            box=np.concatenate([r["box"].reshape(-1, 4) for r in rows]))
        print("DONE", e["run"], flush=True)
    print(f"finished: {len(frozen)} models on the {a.split} split")


if __name__ == "__main__":
    main()
