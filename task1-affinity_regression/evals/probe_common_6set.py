"""probe_common_6set.py — shared frozen-feature probe helpers for the 6 canonical test
sets (FULL, CL3, CL3-ID60, CL3-ID30, CASF-nontrain, CASF-clean; CASF-leaky excluded).

Extracted from the retired tta_6set_probe.py so the pieces reused elsewhere
(probe_valselect.py) have a stable home. This module carries ONLY the reusable helpers —
feature/label/split loaders, the canonical cohort definitions, the small MLP probe head,
and the metric function. Consumers own their own train/predict loop.

The protocol differs from sixset.py: one head trained on the lp_edrscc_v2 train set predicts all
six cohorts, CL3 included, where sixset.py trains a second head on lp_edrscc_v2_cl123.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import LP_CSV, SPLITS  # noqa: E402

HP = dict(hidden=128, dropout=0.1, lr=1e-3, wd=1e-4, epochs=200, patience=30, bs=64)


class MLP(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.ReLU(), nn.Dropout(p),
            nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(p),
            nn.Linear(h // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_feats(path):
    d = torch.load(path, weights_only=False)
    feats = d.get("features", d.get("feat"))
    return {p: np.asarray(v.numpy() if hasattr(v, "numpy") else v, dtype=np.float32)
            for p, v in feats.items()}


def load_pK():
    import pandas as pd
    lp = pd.read_csv(LP_CSV).rename(
        columns={"Unnamed: 0": "pid"})
    lp["pid"] = lp["pid"].astype(str).str.lower()
    return {p: float(v) for p, v in zip(lp["pid"], lp["value"]) if v == v}


def v2_split():
    m = {}
    for r in csv.DictReader(open(SPLITS / "lp_edrscc_v2.csv")):
        m[r["pid"].lower()] = r["split"]
    return m


def cohort_pids(name):
    """pids of a voxbind/splits cohort CSV."""
    return {r["pid"].lower() for r in csv.DictReader(open(SPLITS / name))}


def cohorts(v2):
    """The 6 canonical test sets as pid-sets (CASF-leaky excluded)."""
    rows = list(csv.DictReader(open(SPLITS / "casf2016_eval.csv")))
    casf = [r["pid"].lower() for r in rows]
    nontrain = {r["pid"].lower() for r in rows if r["in_v2train"] == "0"}
    clean = {p for p in casf if v2.get(p) not in ("train", "val")}
    full = {p for p, s in v2.items() if s == "test"}
    cl3 = {r["pid"].lower() for r in csv.DictReader(open(SPLITS / "lp_edrscc_v2_cl123.csv")) if r["split"] == "test"}
    return {
        "FULL":          full,
        "CL3":           cl3,
        "CL3-ID60":      cohort_pids("cl123_test_novel60_cohort.csv"),
        "CL3-ID30":      cohort_pids("cl123_test_novel30_cohort.csv"),
        "CASF-nontrain": nontrain,
        "CASF-clean":    clean,
    }


def metrics(pred, ytrue, keep):
    pids = [p for p in pred if p in keep]
    if len(pids) < 3:
        return None
    y = np.array([ytrue[p] for p in pids])
    yh = np.array([pred[p] for p in pids])
    return (float(pearsonr(y, yh)[0]), float(spearmanr(y, yh)[0]),
            float(np.sqrt(((y - yh) ** 2).mean())), len(pids))
