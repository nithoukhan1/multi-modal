"""Gate G1 (ECR-Frac region-vs-context go/no-go), decided from diagnostics JSONs of the 3 baseline seeds.

Pre-specified on 2026-11-30, before any baseline-weight diagnostic was run.

For each seed, family f and severity s (moderate and severe), with clean values on the same fracture images:
    dLoc[m] = clean loc_recall   - loc_recall under mode m     (m = region, context, random)
    dSub[m] = clean subtype_acc  - subtype_acc under mode m
Summary per seed = mean over the 4 families at the moderate and severe levels (8 conditions).

G1 PASSES only if BOTH hold in all 3 seeds (same sign) with mean magnitude >= 0.03 (3 points):
  (a) Region specificity: corrupting the fracture region hurts more than an area-matched random patch,
      on localisation or subtype:  max(dLoc[region]-dLoc[random], dSub[region]-dSub[random]) >= 0.03
  (b) Differential error pattern: region and context damage localisation and subtype differently:
      D = (dSub[region] - dLoc[region]) - (dSub[context] - dLoc[context]);  |D| >= 0.03 with the same sign
If (a) holds but (b) does not, the diagnostics support only a single shared reliability weight, which removes
ECR-Frac's main claimed novelty (separate localisation and subtype weights) -> G1 = FAIL (revise or stop).

Subtype accuracy is measured among localised boxes only; conditions with fewer than 20 localised boxes are left out
of the dSub averages (undefined or unstable), and this is reported.

Usage: python -m ecr_frac.gate_g1 d_s0.json d_s1.json d_s2.json --out gate_g1.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LEVELS = ("moderate", "severe")
THRESH = 0.03
MIN_LOC = 20  # minimum localised fracture boxes for a subtype-accuracy value to count


def per_seed(d: dict) -> dict:
    clean = d["D00_clean"]["fracture_images"]
    vals = {m: {"dLoc": [], "dSub": []} for m in ("region", "context", "random")}
    for key, modes in d["D02"].items():
        if key.split("/")[1] not in LEVELS:
            continue
        for m, v in modes.items():
            vals[m]["dLoc"].append(clean["loc_recall"] - v["loc_recall"])
            # subtype accuracy is only defined among localised boxes; skip conditions with < MIN_LOC of them
            if v["subtype_acc"] is not None and v.get("n_localised", MIN_LOC) >= MIN_LOC:
                vals[m]["dSub"].append(clean["subtype_acc"] - v["subtype_acc"])
    s = {m: {k: float(np.mean(x)) for k, x in v.items()} for m, v in vals.items()}
    a = max(s["region"]["dLoc"] - s["random"]["dLoc"], s["region"]["dSub"] - s["random"]["dSub"])
    D = (s["region"]["dSub"] - s["region"]["dLoc"]) - (s["context"]["dSub"] - s["context"]["dLoc"])
    return {"means": s, "a_region_specificity": a, "b_differential_D": D}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = [per_seed(json.loads(Path(p).read_text())) for p in a.jsons]
    A = [s["a_region_specificity"] for s in seeds]
    D = [s["b_differential_D"] for s in seeds]
    a_ok = all(x >= THRESH for x in A)
    b_ok = (all(x >= THRESH for x in D) or all(x <= -THRESH for x in D))
    verdict = "PASS" if (a_ok and b_ok) else "FAIL"
    out = {"files": a.jsons, "threshold": THRESH, "per_seed": seeds, "a_values": A, "b_values": D,
           "a_region_specificity_ok": a_ok, "b_differential_ok": b_ok, "G1": verdict}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=1))


if __name__ == "__main__":
    main()
