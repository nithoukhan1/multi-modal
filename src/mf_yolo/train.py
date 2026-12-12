"""Single entry point for every training run (baselines now, MF-YOLO later).

Example (Kaggle):
    python -m mf_yolo.train --config configs/B2_yolo11n_flat.yaml --seed 0 --project /kaggle/working/runs
Smoke test (any machine):
    python -m mf_yolo.train --config configs/B2_yolo11n_flat.yaml --seed 0 --project runs --smoke
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import yaml

from . import CLASS_NAMES, FRACTURE_IDS
from .data import (check_counts, count_split, find_grazpedwri, find_hbfmid, find_weights, write_data_yaml,
                   write_grazpedwri_yaml)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       text=True).strip()
    except Exception:
        return "unknown"


def env_receipt() -> dict:
    import torch
    import ultralytics
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "ultralytics": ultralytics.__version__, "gpu": gpu,
            "gpu_count": torch.cuda.device_count(), "commit": git_commit()}


def metrics_dict(m) -> dict:
    """Overall + per-class metrics from an Ultralytics DetMetrics object."""
    b = m.box
    per_class = {}
    for k, ci in enumerate(b.ap_class_index):
        ci = int(ci)
        per_class[CLASS_NAMES[ci]] = {"AP50": float(b.ap50[k]), "AP50_95": float(b.ap[k]),
                                      "P": float(b.p[k]), "R": float(b.r[k])}
    present_frac = [CLASS_NAMES[i] for i in FRACTURE_IDS if CLASS_NAMES[i] in per_class]
    frac_macro = (sum(per_class[c]["AP50_95"] for c in present_frac) / len(present_frac)) if present_frac else None
    frac_macro50 = (sum(per_class[c]["AP50"] for c in present_frac) / len(present_frac)) if present_frac else None
    return {"mAP50": float(b.map50), "mAP50_95": float(b.map), "precision": float(b.mp), "recall": float(b.mr),
            "fracture_macro_mAP50_95": frac_macro, "fracture_macro_mAP50": frac_macro50,
            "fracture_classes_evaluated": present_frac, "per_class": per_class,
            "speed_ms": {k: float(v) for k, v in m.speed.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--data-root", default=None, help="'Bone Fractures Detection' folder (auto on Kaggle)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 5%% of train images, for testing only")
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override epochs (sanity checks only)")
    ap.add_argument("--fold", type=int, default=None,
                    help="grouped 5-fold cross-validation: validate on fold k (0-4), train on the other four")
    ap.add_argument("--tune-fold", type=int, default=None, choices=range(5),
                    help="hyperparameter tuning: official training images only; validate on fold k, train on the rest")
    args = ap.parse_args()
    if args.fold is not None and args.tune_fold is not None:
        raise SystemExit("use --fold or --tune-fold, not both")

    cfg = yaml.safe_load(Path(args.config).read_text())
    dataset = cfg.get("dataset", "hbfmid")
    if (args.fold is not None or args.tune_fold is not None) and dataset != "hbfmid":
        raise SystemExit("--fold and --tune-fold apply to HBFMID only")
    run_id = args.run_id or (f"{cfg['id']}_s{args.seed}" + (f"_f{args.fold}" if args.fold is not None else "")
                             + (f"_t{args.tune_fold}" if args.tune_fold is not None else "")
                             + ("_smoke" if args.smoke else "") + (f"_e{args.epochs}" if args.epochs else ""))
    out = Path(args.project) / run_id
    out.mkdir(parents=True, exist_ok=True)

    if dataset == "grazpedwri":  # M1 pretraining source (fracture-only GRAZPEDWRI-DX, patient split)
        root = find_grazpedwri(args.data_root)
        counts = json.loads((root / "summary.json").read_text())
        data_yaml = write_grazpedwri_yaml(root, out / "grazpedwri_runtime.yaml", box_scale=cfg.get("box_scale"))
    else:
        root = find_hbfmid(args.data_root)
        counts = count_split(root)
        problems = check_counts(counts)
        if problems:
            raise SystemExit(f"Dataset check FAILED: {problems}")
        subset = cfg.get("train_subset")
        if subset and not Path(subset).is_absolute():
            subset = str(Path(__file__).resolve().parents[2] / subset)
        tune = args.tune_fold is not None
        if args.fold is not None or tune:
            if subset:
                raise SystemExit("--fold and --tune-fold cannot be combined with train_subset")
            from .cv import write_fold_yaml
            data_yaml = write_fold_yaml(root, args.tune_fold if tune else args.fold, out, tune=tune)
        else:
            data_yaml = write_data_yaml(root, out / "hbfmid_runtime.yaml", train_subset=subset)

    pretrained = cfg.get("train", {}).get("pretrained")
    pretrained_file = find_weights(pretrained) if isinstance(pretrained, str) else None
    receipt = {"run_id": run_id, "config_file": args.config, "config": cfg, "seed": args.seed, "fold": args.fold,
               "tune_fold": args.tune_fold,
               "pretrained_file": pretrained_file, "smoke": args.smoke, "data_root": str(root), "counts": counts, "env": env_receipt(),
               "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1))

    if cfg.get("model_modules") == "litefracnet":  # LiteFracNet re-implementation: teach the YAML parser its modules
        import litefracnet
        litefracnet.register()
    from ultralytics import YOLO
    method = cfg.get("method", "flat")
    model = YOLO(cfg["model"], task="detect") if cfg.get("model_modules") else YOLO(cfg["model"])
    extra = {}
    if method == "head":  # MF-YOLO and all controls that change the head or the loss
        from .model import MFTrainer
        MFTrainer.opts = dict(cfg["head"])
        extra["trainer"] = MFTrainer
    elif method == "fracevi":  # FracEvi-YOLO modules A-D (switches in cfg["fracevi"])
        from fracevi.model import FracEviTrainer
        FracEviTrainer.fracevi = dict(cfg.get("fracevi", {}))
        extra["trainer"] = FracEviTrainer
    elif method == "fracedge":  # FracEdge-YOLO modules M1-M4 (switches in cfg["fracedge"])
        from fracedge.model import FracEdgeTrainer
        FracEdgeTrainer.fracedge = dict(cfg.get("fracedge", {}))
        extra["trainer"] = FracEdgeTrainer
    elif method == "feh":  # FEH-YOLO: training-only fracture-evidence heatmap supervision
        from .feh import FEHTrainer
        FEHTrainer.feh = dict(cfg.get("feh", {}))
        extra["trainer"] = FEHTrainer
    elif method == "ecr":  # ECR-Frac and its consistency control (two-view training)
        from ecr_frac.consistency import ECRTrainer
        ECRTrainer.ecr = dict(cfg["ecr"])
        extra["trainer"] = ECRTrainer
    elif method != "flat":
        raise ValueError(f"unknown method '{method}'")
    if cfg.get("deg_head"):  # ECR-B04: corruption augmentation + training-only degradation predictor
        from ecr_frac.degradation_head import make_deg_trainer
        extra["trainer"] = make_deg_trainer(float(cfg["deg_head"]["p"]), float(cfg["deg_head"]["alpha"]))
    if cfg.get("corrupt_aug"):  # ECR-B01: standard corruption augmentation during training
        from ultralytics.models.yolo.detect import DetectionTrainer
        from ecr_frac.robust_train import make_robust_trainer
        extra["trainer"] = make_robust_trainer(extra.get("trainer", DetectionTrainer), float(cfg["corrupt_aug"]["p"]))

    if cfg.get("noise_box"):  # FracPrior-YOLO M3: noise-aware box learning (Gaussian edge-distribution targets)
        from ultralytics.models.yolo.detect import DetectionTrainer
        from .noise_box import make_noise_box_trainer
        extra["trainer"] = make_noise_box_trainer(extra.get("trainer", DetectionTrainer), dict(cfg["noise_box"]))
    if cfg.get("pretrained_reinit"):  # M1b: transfer pretrained weights except these parameter groups
        from ultralytics.models.yolo.detect import DetectionTrainer
        from .transfer import make_partial_transfer_trainer
        extra["trainer"] = make_partial_transfer_trainer(extra.get("trainer", DetectionTrainer),
                                                         list(cfg["pretrained_reinit"]))
    train_args = dict(cfg["train"])
    if pretrained_file:  # Ultralytics copies every layer whose name and shape match (all but the class outputs)
        train_args["pretrained"] = pretrained_file
    if args.smoke:
        train_args.update(epochs=1, fraction=0.05, plots=False)
    if args.epochs is not None:
        train_args["epochs"] = args.epochs
    if args.device is not None:
        train_args["device"] = args.device
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train(data=str(data_yaml), seed=args.seed, project=str(out), name="train", exist_ok=True,
                **train_args, **extra)
    train_sec = time.time() - t0
    batch_used = int(model.trainer.batch_size)  # Ultralytics halves the batch after an out-of-memory error
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None

    best = out / "train" / "weights" / "best.pt"
    vmodel = YOLO(str(best))
    vm = vmodel.val(data=str(data_yaml), split="val", imgsz=train_args.get("imgsz", 640), batch=16,
                    project=str(out), name="val", exist_ok=True, plots=True,
                    device=train_args.get("device"))
    res = metrics_dict(vm) if dataset == "hbfmid" else {
        "mAP50": float(vm.box.map50), "mAP50_95": float(vm.box.map), "precision": float(vm.box.mp),
        "recall": float(vm.box.mr), "dataset": dataset}
    res.update(run_id=run_id, split="val", train_seconds=round(train_sec, 1),
               epochs=train_args.get("epochs"), sec_per_epoch=round(train_sec / max(train_args.get("epochs", 1), 1), 1),
               best_weights=str(best), fold=args.fold, tune_fold=args.tune_fold,
               imgsz=train_args.get("imgsz", 640), batch_requested=train_args.get("batch"), batch_used=batch_used,
               peak_gpu_gb=peak_gb)
    if args.tune_fold is not None:  # numbers for the image-size (and later) sensitivity tables
        from ultralytics.utils.torch_utils import get_flops
        from .evaluate import run as predict_rows
        from .tune_eval import size_ap, tune_items
        net = YOLO(str(best)).model
        res["parameters"] = sum(p.numel() for p in net.parameters())
        res["gflops"] = round(float(get_flops(net, res["imgsz"])), 2)
        res["fracture_size_ap"] = size_ap(predict_rows(best, tune_items(out / "fold_val.txt"), imgsz=res["imgsz"],
                                                       device=train_args.get("device")))
    (out / "val_metrics.json").write_text(json.dumps(res, indent=1))
    receipt["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}, indent=1))


if __name__ == "__main__":
    main()
