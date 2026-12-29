"""Train a probe head per split and seed on one frozen-feature cache, and score it on the test sets.

    python -m src.evaluate CACHE.pt [data=sixset] [data.seeds=3] [--head default] [--csv OUT]

The data config (configs/data/) lists the splits. Every split has its own train / val / test
partition (voxbind/splits/<split>.csv), so each is scored by its own heads: per seed, a head
(head.train_one) is trained on the split's train set, early-stopped on its val Spearman, and scored
on each of the split's test sets — the split's own test set (pid file null) and cohorts named by a
pid file in voxbind/splits/. A cohort pid outside the split's test set is scored as well; one in the
split's train set is an error, and one in its val set is reported, since early stopping saw it
(CASF-nontrain has 32 such pids in the lp_edrscc_v2 val set).

These are task1-affinity_regression/baselines/evaluate.py's test sets and scoring, so a row here and a baseline's row in
exps/task1/baselines/<method>.csv measure the same thing.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from .metrics import regression

from .config import test_sets
from .data import build_dataset, load_frozen_split_map, load_lp_index
from .head import train_one
from .paths import FEATURES, LP_CSV, SPLITS


def head_args(head, heads: dict) -> dict:
    """A name in heads (configs/model/_base.yaml), or a dict that overrides the default head's arguments."""
    if isinstance(head, str):
        return dict(heads[head])
    unknown = set(head) - set(heads["default"])
    if unknown:
        raise ValueError(f"unknown probe-head arguments {sorted(unknown)}; known: {sorted(heads['default'])}")
    return dict(heads["default"], **head)


def pid_set(name: str | None, split: str) -> set:
    with open(SPLITS / (name or f"{split}.csv")) as fh:
        return {r["pid"].lower() for r in csv.DictReader(fh) if name or r["split"] == "test"}


def score(pred: dict, labels: dict, keep: set) -> dict:
    """task1-affinity_regression/baselines/evaluate.py's score: Pearson r, Spearman rho and RMSE over keep ∩ predictions."""
    pids = sorted(p for p in keep if p in pred and p in labels)
    if len(pids) != len(keep) or len(pids) < 3:
        raise ValueError(f"CoDE scored {len(pids)}/{len(keep)} requested complexes")
    return regression([pred[p] for p in pids], [labels[p] for p in pids])


def load_cache(path) -> tuple[dict, dict]:
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob.pop("features"), blob


def datasets(features: dict, lp, sets: dict, drop_covalent: bool = True, log=print) -> dict:
    """split -> data.build_dataset arrays; a split's test arrays also hold its cohort pids."""
    labels = {p: float(v) for p, v in zip(lp["pdb_id"], lp["pK"]) if v == v}
    out = {}
    for split, named in sets.items():
        split_map, _ = load_frozen_split_map(split)
        d = build_dataset(features, lp, drop_covalent=drop_covalent, cl1_only=False, target_map=None,
                          split_map=split_map)
        cohorts = {p for f in named.values() if f for p in pid_set(f, split)}
        extra = sorted((cohorts - set(d["test"]["pid"])) & set(features) & set(labels))
        seen = {part: [p for p in extra if split_map.get(p) == part] for part in ("train", "val")}
        if seen["train"]:
            raise ValueError(f"{split}: {len(seen['train'])} cohort pids are in its train set, "
                             f"e.g. {seen['train'][:5]}")
        if seen["val"]:
            log(f"  {split}: {len(seen['val'])} cohort pids are in its val set, which early stopping sees")
        if extra:
            d["test"]["X"] = np.concatenate([d["test"]["X"],
                                             np.stack([features[p].numpy() for p in extra]).astype(np.float32)])
            d["test"]["y"] = np.concatenate([d["test"]["y"], np.array([labels[p] for p in extra], np.float32)])
            d["test"]["pid"] = list(d["test"]["pid"]) + extra
        out[split] = d
    return out


def evaluate(features: dict, head: dict, data: dict, device: str, log=print) -> list:
    """One row per (split, test set, seed): n, pearson, spearman, rmse, val_spearman, val_rmse."""
    lp = load_lp_index(LP_CSV)
    labels = {p: float(v) for p, v in zip(lp["pdb_id"], lp["pK"]) if v == v}
    sets = test_sets(data)
    rows = []
    for split, d in datasets(features, lp, sets, data["drop_covalent"], log).items():
        log(f"  {split}: train {len(d['train']['pid'])} val {len(d['val']['pid'])} "
            f"test and cohorts {len(d['test']['pid'])}")
        for seed in range(data["seeds"]):
            m = train_one(d, seed=seed, device=device, head="scalar", **head)
            pred = dict(zip(d["test"]["pid"], m["_pred_te"]))
            for test_set, pid_file in sets[split].items():
                s = score(pred, labels, pid_set(pid_file, split))
                rows.append({"split": split, "test_set": test_set, "seed": seed, **s,
                             "val_spearman": float(m["best_val_spearman"]),
                             "val_rmse": float(m["val_rmse"])})
    return rows


def validation_rho(features: dict, head: dict, data: dict, device: str) -> float:
    """Mean best validation Spearman of the head on data.select_split; picks a readout layer."""
    split = data["select_split"]
    lp = load_lp_index(LP_CSV)
    d = datasets(features, lp, {split: dict(data["test_sets"][split])}, data["drop_covalent"], log=lambda _: None)[split]
    return float(np.mean([train_one(d, seed=s, device=device, head="scalar", **head)["best_val_spearman"]
                          for s in range(data["select_seeds"])]))


def summary(rows: list) -> dict:
    """test set -> n and (mean, population std) over seeds of r, rho, RMSE, and the head's val rho/RMSE.

    val_rmse is skipped for rows written before it was recorded, so an older CSV still summarises.
    """
    out = {}
    for test_set in dict.fromkeys(r["test_set"] for r in rows):
        sub = [r for r in rows if r["test_set"] == test_set]
        out[test_set] = {"n": sub[0]["n"], "seeds": len(sub), **{
            k: [float(np.mean([r[k] for r in sub])), float(np.std([r[k] for r in sub]))]
            for k in ("pearson", "spearman", "rmse", "val_spearman", "val_rmse")
            if k in sub[0]}}
    return out


def table(summ: dict) -> str:
    columns = {"pearson": "r", "spearman": "ρ", "rmse": "RMSE",
               "val_spearman": "val ρ", "val_rmse": "val RMSE"}
    header = "  ".join(f"{label:>12}" for label in columns.values())
    lines = [f"  {'test set':<14}{'n':>5}  {header}"]
    for name, scores in summ.items():
        cells = []
        for key in columns:
            if key in scores:
                mean, std = scores[key]
                cells.append(f"{mean:.3f}±{std:.3f}")
            else:
                cells.append("-")
        lines.append(f"  {name:<14}{scores['n']:>5}  " + "  ".join(c.rjust(12) for c in cells))
    return "\n".join(lines)


def main():
    from .config import compose
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cache", help="a src.features cache (.pt), absolute or under dataset/data/pdbbind/features/")
    ap.add_argument("overrides", nargs="*", help="Hydra overrides of configs/main.yaml, e.g. data=sixset data.seeds=3")
    ap.add_argument("--head", default="default", help="a head of configs/model/_base.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--csv", default=None, help="write the per-seed rows here")
    args = ap.parse_intermixed_args()
    cfg = compose(["model=_base", *args.overrides], complete=False)
    path = Path(args.cache) if Path(args.cache).is_absolute() else FEATURES / args.cache
    features, meta = load_cache(path)
    print(f"{path.name}: {len(features)} complexes, dim {meta.get('feature_dim')}, "
          f"epoch {meta.get('epoch')}, run {meta.get('exp_dir')}, head {args.head}, data {cfg['data']['name']}")
    rows = evaluate(features, head_args(args.head, cfg["model"]["heads"]), cfg["data"], args.device)
    print(table(summary(rows)))
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
