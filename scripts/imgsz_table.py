"""Image-size study (notes/28): paper-ready tables from the tuning runs in experiments/results/.

    python scripts/imgsz_table.py            # writes experiments/results/imgsz_study/ (local, not in git)

Reads <config id>_s0_t<fold>/val_metrics.json. Stops if a run is missing (use --partial to look at unfinished results)
or if a run was trained with a smaller batch than requested (out-of-memory fallback), because it is then not comparable.
"""
import csv, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = [("YOLO11n", "B2_yolo11n_flat"), ("ECR-Frac", "ECR_M_ecr_frac")]
SIZES, FOLDS = (640, 800, 960), (0, 1)
METRICS = [("mAP50", "mAP50"), ("mAP50-95", "mAP50_95"), ("Fracture mAP50-95", "frac"),
           ("AP50 < 96 px", "small"), ("AP50 >= 96 px", "large")]


def run_id(base, size, fold):
    return f"{base}{'' if size == 640 else f'_img{size}'}_s0_t{fold}"


def read(d):
    v = json.load(open(d / "val_metrics.json"))
    assert v["tune_fold"] is not None and v["split"] == "val", d
    if v["batch_used"] != v["batch_requested"]:
        raise SystemExit(f"{d.name}: batch {v['batch_used']} instead of {v['batch_requested']}, rerun it")
    s = v["fracture_size_ap"]
    if not v["gflops"]:
        raise SystemExit(f"{d.name}: GFLOPs is 0 (ultralytics-thop missing); compute it before making the table")
    return {"mAP50": 100 * v["mAP50"], "mAP50_95": 100 * v["mAP50_95"], "frac": 100 * v["fracture_macro_mAP50_95"],
            "small": 100 * s["small_medium"]["AP50"], "large": 100 * s["large"]["AP50"], "params_M": v["parameters"] / 1e6,
            "gflops": v["gflops"], "ms": v["speed_ms"]["inference"], "gb": v["peak_gpu_gb"],
            "h": v["train_seconds"] / 3600}


def collect(results, partial=False):
    runs, missing = {}, []
    for name, base in MODELS:
        for size in SIZES:
            for f in FOLDS:
                d = Path(results) / run_id(base, size, f)
                if (d / "val_metrics.json").exists():
                    runs[name, size, f] = read(d)
                else:
                    missing.append(d.name)
    if missing and not partial:
        raise SystemExit(f"missing runs: {missing}")
    return runs, missing


def table(runs):
    rows = []
    for name, _ in MODELS:
        for size in SIZES:
            r = [runs[name, size, f] for f in FOLDS if (name, size, f) in runs]
            if not r:
                continue
            row = {"model": name, "size": size, "folds": len(r)}
            row.update({k: sum(x[k] for x in r) / len(r) for k in r[0]})
            both = [(runs[name, size, f], runs[name, 640, f]) for f in FOLDS
                    if (name, size, f) in runs and (name, 640, f) in runs]
            row["d50"] = [a["mAP50"] - b["mAP50"] for a, b in both]
            row["d95"] = [a["mAP50_95"] - b["mAP50_95"] for a, b in both]
            rows.append(row)
    return rows


def verdict(rows):
    """Gate fixed in notes/27 and 28: a larger size must gain >= 1.0 mAP50-95 (mean of both folds) over 640."""
    out = {}
    for name, _ in MODELS:
        c = [(sum(r["d95"]) / len(r["d95"]), r["size"]) for r in rows
             if r["model"] == name and r["size"] != 640 and len(r["d95"]) == len(FOLDS)]
        g, s = max(c, default=(0.0, 640))
        out[name] = (s, g) if g >= 1.0 else (640, g)
    return out


def write(rows, runs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = list(next(iter(runs.values())))
        w.writerow(["model", "size", "fold"] + keys)
        w.writerows([[n, s, k] + [round(v[c], 3) for c in keys] for (n, s, k), v in runs.items()])
    cols = METRICS + [("GFLOPs", "gflops"), ("Inference (ms)", "ms"), ("Training (h)", "h")]
    head = ["Model", "Image size"] + [c for c, _ in cols] + ["Gain over 640, mAP50-95 (fold 0, fold 1)"]
    body = [[r["model"], str(r["size"])] + [f"{r[k]:.1f}" if k not in ("mAP50", "mAP50_95", "frac") else f"{r[k]:.2f}" for _, k in cols]
            + ["reference" if r["size"] == 640 else ", ".join(f"{x:+.2f}" for x in r["d95"]) or "no 640 run"] for r in rows]
    with open(out / "table.csv", "w", newline="") as f:
        csv.writer(f).writerows([head] + body)
    note = ("Mean of two held-out folds of the official training images, seed 0. AP50 < 96 px and >= 96 px: class-agnostic "
            "fracture AP by box side in the 640 x 640 source image.")
    (out / "table.md").write_text("\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                                            + ["| " + " | ".join(b) + " |" for b in body]) + f"\n\n{note}\n", encoding="utf-8")
    esc = lambda s: s.replace(">=", "$\\geq$").replace("<", "$<$")
    tex = ["\\begin{table}[t]", "\\caption{Sensitivity to the input image size. " + esc(note) + "}", "\\label{tab:imgsz}",
           "\\centering\\small", "\\begin{tabular}{ll" + "c" * (len(head) - 3) + "}", "\\toprule",
           " & ".join(esc(h) for h in head[:-1]) + " \\\\", "\\midrule"]
    for i, b in enumerate(body):
        if i and body[i - 1][0] != b[0]:
            tex.append("\\midrule")
        tex.append(" & ".join(b[:-1]) + " \\\\")
    (out / "table.tex").write_text("\n".join(tex + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]) + "\n", encoding="utf-8")


def main():
    partial = "--partial" in sys.argv
    runs, missing = collect(REPO / "experiments" / "results", partial)
    if not runs:
        raise SystemExit("no image-size runs found")
    rows = table(runs)
    out = REPO / "experiments" / "results" / "imgsz_study"
    write(rows, runs, out)
    print((out / "table.md").read_text(encoding="utf-8"))
    if missing:
        print("missing:", missing)
    else:
        for n, (s, g) in verdict(rows).items():
            print(f"{n}: use {s} px (best larger size gained {g:+.2f} mAP50-95; needed +1.00)")


if __name__ == "__main__":
    main()
