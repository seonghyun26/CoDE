"""Frozen affinity splits shared by the native runners and the scorer."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from functools import lru_cache

from src.paths import LP_CSV, REPO, SPLITS

sys.path.insert(0, str(REPO))
from voxbind.splits import load_split as load_frozen_split

V2 = "lp_edrscc_v2"
CL3 = "lp_edrscc_v2_cl123"

CL3_SETS = [
    ("CL3", None),
    ("CL3-ID60", "cl123_test_novel60_cohort.csv"),
    ("CL3-ID30", "cl123_test_novel30_cohort.csv"),
]


def test_sets(split):
    if split == V2:
        return {
            "test": [("FULL", None)],
            "casf": [
                ("CASF-nontrain", "casf2016_nontrain_cohort.csv"),
                ("CASF-clean", "casf2016_clean_cohort.csv"),
            ],
        }
    if split == CL3 or split.startswith(CL3 + "_ID"):
        return {"test": CL3_SETS}
    return {"test": [("test", None)]}


@lru_cache(None)
def load_labels():
    with LP_CSV.open() as fh:
        rows = csv.reader(fh)
        col = next(rows).index("value")
        return {r[0].lower(): float(r[col]) for r in rows if r[col] not in ("", "nan")}


@dataclass(frozen=True)
class Split:
    name: str
    train: frozenset
    val: frozenset
    test: frozenset


@lru_cache(None)
def load_split(name):
    try:
        rows = load_frozen_split(name)
    except KeyError as exc:
        raise ValueError(f"Unknown frozen split: {name}") from exc
    parts = {key: frozenset(ids) for key, ids in rows.items()}
    if not all(parts.values()):
        raise ValueError(f"{name}: empty partition")
    if len(set().union(*parts.values())) != sum(map(len, rows.values())):
        raise ValueError(f"{name}: repeated complex")
    return Split(name, **parts)


@lru_cache(None)
def pid_set(name, split):
    if not name:
        return load_split(split).test
    with (SPLITS / name).open() as fh:
        return frozenset(r["pid"].lower() for r in csv.DictReader(fh))


@lru_cache(None)
def published_counts(method):
    path = REPO / "results/task1-affinity/methods" / f"{method}.csv"
    if not path.is_file():
        return {}
    with path.open(newline="") as stream:
        return {(row["split"], row["test_set"]): int(row["n"]) for row in csv.DictReader(stream)
                if row["method"] == method and row["source"] == "evaluated"}


def check_count(method, split, cohort, n, total):
    minimum = max(3, published_counts(method).get((split, cohort), total))
    if not minimum <= n <= total:
        raise ValueError(f"{method} {split} {cohort}: scored {n}/{total}, expected at least {minimum}")


def expected(model, splits, seeds):
    return {
        (split, cohort, seed)
        for split in splits
        for kind, sets in test_sets(split).items()
        if kind == "test" or model.casf
        for cohort, _ in sets
        for seed in model.seeds(seeds)
    }
