"""Morphology taxonomy for HBFMID and its experimental variants.

Literature basis (see notes/05_I1_DETAILED_DESIGN.md):
  simple = spiral / oblique / transverse; multifragmentary = segmental / comminuted
      -> AO/OTA Fracture and Dislocation Classification Compendium 2018 (doi:10.1097/BOT.0000000000001063)
  incomplete = greenstick (+ linear)
      -> AO Pediatric Comprehensive Classification (Slongo et al. 2006, doi:10.1097/01.bpo.0000187989.64021.ml)
  displacement modifier -> Parvin & Rahman 2024 (base paper), Sec. 1 / Fig. 1

Factor-channel layout of the MF head (per anchor):
  [ root (1, 'f' fracture-ness) | healthy (1) | group logits (nG) | pattern logits, group by group (nP) | displacement (0/1) ]
"""
from __future__ import annotations

import random

import torch

from . import CLASS_NAMES, HEALTHY_ID

# Training-set box counts per class id (from reports/data_audit/class_distribution.csv)
TRAIN_COUNTS = {0: 168, 1: 81, 2: 54, 3: 21, 4: 342, 5: 48, 6: 18, 7: 66, 8: 630, 9: 120}

# Pattern units: a pattern plus, where defined, the class ids for (not-displaced, displaced)
# id order of classes: 0 Comminuted, 1 Greenstick, 2 Healthy, 3 Linear, 4 Oblique Displaced, 5 Oblique,
#                      6 Segmental, 7 Spiral, 8 Transverse Displaced, 9 Transverse
PATTERN_UNITS = {
    "transverse": {"classes": {0: 9, 1: 8}},  # displacement 0 -> class 9, 1 -> class 8
    "oblique": {"classes": {0: 5, 1: 4}},
    "spiral": {"classes": {None: 7}},
    "comminuted": {"classes": {None: 0}},
    "segmental": {"classes": {None: 6}},
    "greenstick": {"classes": {None: 1}},
    "linear": {"classes": {None: 3}},
}

CLINICAL_GROUPS = {
    "simple": ["transverse", "oblique", "spiral"],
    "multi": ["comminuted", "segmental"],
    "incomplete": ["greenstick", "linear"],
}


class Taxonomy:
    """Index tensors describing how 10 class scores are composed from factor logits.

    Attributes (all plain tensors / ints, picklable):
        groups: list of (group name, [pattern names])
        use_root: multiply by a shared fracture-ness factor (False = ablation A1, groups become sigmoids)
        use_disp: share a displacement factor (False = ablation A3, displaced variants become own patterns)
        cls_group, cls_pattern: long tensors (10,), global group / pattern index per class (-1 for Healthy)
        cls_disp: long tensor (10,), 1 displaced, 0 not displaced, -1 undefined
        group_slices: list of (start, end) pattern index ranges per group
        log_prior_group, log_prior_pattern: training-frequency log priors (for logit adjustment)
    """

    def __init__(self, groups: dict[str, list[str]], use_root: bool = True, use_disp: bool = True,
                 name: str = "clinical"):
        self.name, self.use_root, self.use_disp = name, use_root, use_disp
        units = {}
        for p, u in PATTERN_UNITS.items():
            if use_disp or None in u["classes"]:
                units[p] = u["classes"]
            else:  # A3: split displaced/non-displaced into two independent patterns
                units[p + "_nd"] = {None: u["classes"][0]}
                units[p + "_d"] = {None: u["classes"][1]}
        if not use_disp:
            groups = {g: [q for p in ps for q in ([p] if p in units else [p + "_nd", p + "_d"])]
                      for g, ps in groups.items()}
        self.groups = list(groups.items())
        cls_group = [-1] * 10
        cls_pattern = [-1] * 10
        cls_disp = [-1] * 10
        self.group_slices, pidx = [], 0
        pattern_names = []
        for gi, (g, plist) in enumerate(self.groups):
            start = pidx
            for p in plist:
                for d, c in units[p].items():
                    cls_group[c], cls_pattern[c] = gi, pidx
                    cls_disp[c] = -1 if d is None else d
                pattern_names.append(p)
                pidx += 1
            self.group_slices.append((start, pidx))
        assert sorted(c for c in range(10) if cls_group[c] >= 0) == [c for c in range(10) if c != HEALTHY_ID], \
            "every fracture class must map to exactly one group"
        self.pattern_names = pattern_names
        self.nG, self.nP = len(self.groups), pidx
        self.has_disp = use_disp
        self.n_factors = 2 + self.nG + self.nP + (1 if self.has_disp else 0)
        self.cls_group = torch.tensor(cls_group)
        self.cls_pattern = torch.tensor(cls_pattern)
        self.cls_disp = torch.tensor(cls_disp)
        # priors from training counts
        gcount = torch.zeros(self.nG)
        pcount = torch.zeros(self.nP)
        for c, n in TRAIN_COUNTS.items():
            if c != HEALTHY_ID:
                gcount[cls_group[c]] += n
                pcount[cls_pattern[c]] += n
        self.log_prior_group = (gcount / gcount.sum()).log()
        lp = torch.zeros(self.nP)
        for s, e in self.group_slices:
            lp[s:e] = (pcount[s:e] / pcount[s:e].sum()).log()
        self.log_prior_pattern = lp
        n_disp = sum(TRAIN_COUNTS[c] for c in range(10) if cls_disp[c] == 1)
        n_nd = sum(TRAIN_COUNTS[c] for c in range(10) if cls_disp[c] == 0)
        self.disp_prior_logit = float(torch.tensor(n_disp / max(n_nd, 1)).log()) if self.has_disp else 0.0

    # channel slices -----------------------------------------------------------------
    @property
    def sl_root(self):
        return slice(0, 1)

    @property
    def sl_healthy(self):
        return slice(1, 2)

    @property
    def sl_group(self):
        return slice(2, 2 + self.nG)

    @property
    def sl_pattern(self):
        return slice(2 + self.nG, 2 + self.nG + self.nP)

    @property
    def sl_disp(self):
        return slice(2 + self.nG + self.nP, 3 + self.nG + self.nP)

    def describe(self) -> str:
        rows = [f"Taxonomy '{self.name}' (root={self.use_root}, displacement={self.has_disp}, factors={self.n_factors})"]
        for c in range(10):
            if c == HEALTHY_ID:
                rows.append(f"  {c} {CLASS_NAMES[c]:22s} -> healthy factor")
                continue
            g = self.groups[int(self.cls_group[c])][0]
            p = self.pattern_names[int(self.cls_pattern[c])]
            d = {1: "displaced", 0: "not displaced", -1: "-"}[int(self.cls_disp[c])]
            rows.append(f"  {c} {CLASS_NAMES[c]:22s} -> {g:10s} / {p:14s} / {d}")
        return "\n".join(rows)


def random_groups(seed: int = 1234) -> dict[str, list[str]]:
    """R1 control: same group sizes (3, 2, 2), pattern units shuffled, guaranteed different from clinical."""
    units = list(PATTERN_UNITS)
    rng = random.Random(seed)
    clinical = {frozenset(v) for v in CLINICAL_GROUPS.values()}
    while True:
        rng.shuffle(units)
        g = {"rand_a": units[:3], "rand_b": units[3:5], "rand_c": units[5:7]}
        if not ({frozenset(v) for v in g.values()} & clinical):  # no group identical to a clinical group
            return g


def build_taxonomy(variant: str = "clinical", seed: int = 1234) -> Taxonomy:
    """Variants used in the experiment plan."""
    if variant == "clinical":          # M1
        return Taxonomy(CLINICAL_GROUPS, name=variant)
    if variant == "no_root":           # A1
        return Taxonomy(CLINICAL_GROUPS, use_root=False, name=variant)
    if variant == "no_group":          # A2: one group holding all 7 patterns
        return Taxonomy({"all": [p for ps in CLINICAL_GROUPS.values() for p in ps]}, name=variant)
    if variant == "no_disp":           # A3
        return Taxonomy(CLINICAL_GROUPS, use_disp=False, name=variant)
    if variant == "linear_own":        # S1
        return Taxonomy({"simple": ["transverse", "oblique", "spiral"], "multi": ["comminuted", "segmental"],
                         "incomplete": ["greenstick"], "linear": ["linear"]}, name=variant)
    if variant == "linear_simple":     # S2
        return Taxonomy({"simple": ["transverse", "oblique", "spiral", "linear"], "multi": ["comminuted", "segmental"],
                         "incomplete": ["greenstick"]}, name=variant)
    if variant == "random":            # R1
        return Taxonomy(random_groups(seed), name=f"random_{seed}")
    if variant == "wordtree":          # W1: tree only (no displacement factor); LA/aux switched off in config
        return Taxonomy(CLINICAL_GROUPS, use_disp=False, name=variant)
    raise ValueError(f"unknown taxonomy variant '{variant}'")
