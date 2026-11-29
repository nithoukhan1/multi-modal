"""Summarise verified runs in experiments/results/ (validation only). Usage: python scripts/summarize_runs.py"""
import csv, json, statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "experiments" / "results"
NAMES = ['Comminuted', 'Greenstick', 'Healthy', 'Linear', 'Oblique Displaced', 'Oblique', 'Segmental', 'Spiral',
         'Transverse Displaced', 'Transverse']


def load(run):
    d = R / run
    vm = json.load(open(d / "val_metrics.json")); ev = json.load(open(d / "eval_val.json"))
    fa = json.load(open(d / "eval_fracatlas.json")) if (d / "eval_fracatlas.json").exists() else None
    rows = list(csv.DictReader(open(d / "train_results.csv")))
    k = [c for c in rows[0] if "mAP50-95" in c][0]
    v = [float(x[k]) for x in rows]
    g = ev["group"]["per_class"]
    g3 = [g[n]["AP50_95"] for n in ("simple", "multifragmentary", "incomplete")]
    return {"mAP50": vm["mAP50"], "mAP50_95": vm["mAP50_95"], "frac_macro": vm["fracture_macro_mAP50_95"],
            "group_mean": sum(g3) / 3, "g_simple": g3[0], "g_multi": g3[1], "g_incomplete": g3[2],
            "last20": st.mean(v[-20:]), "P": vm["precision"], "R": vm["recall"],
            "per_class": {n: vm["per_class"][n]["AP50_95"] for n in NAMES if n in vm["per_class"]},
            "fa_ap50": fa["fracture_agnostic"]["per_class"]["fracture"]["AP50"] if fa else None,
            "fa_fp": fa["fp_per_normal_image"] if fa else None}


def main():
    runs = sorted(p.name for p in R.iterdir() if (p / "val_metrics.json").exists())
    keys = ["mAP50", "mAP50_95", "frac_macro", "group_mean", "g_simple", "g_multi", "g_incomplete", "last20", "P", "R"]
    print("%-24s" % "run" + "".join("%9s" % k[:9] for k in keys))
    data = {r: load(r) for r in runs}
    for r in runs:
        print("%-24s" % r + "".join("%9.3f" % data[r][k] for k in keys))
    return data


if __name__ == "__main__":
    main()
