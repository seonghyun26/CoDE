#!/usr/bin/env python3
"""Score the baselines' per-complex predictions on the affinity test sets.

    python task1-affinity_regression/baselines/evaluate.py                     # every baseline with predictions on disk
    python task1-affinity_regression/baselines/evaluate.py --methods get,egnn  # some
    python task1-affinity_regression/baselines/evaluate.py --list              # where each baseline's predictions are read

A baseline's train_eval stage leaves its predictions in that baseline's own format and folder;
adapters.py says where, for each model and seed. They are copied to
exps/task1/baselines/preds/<method>/<split>_<test|casf>_seed<N>.csv (pid, pred), joined
to our labels by PDB id (LP-PDBBind pK, which CASF-2016 shares) and scored on the test sets the
encoders are scored on:

  model trained on     test set        complexes   pids (voxbind/splits/)
  lp_edrscc_v2         FULL            1,320       the split's test set
                       CASF-nontrain     124       casf2016_nontrain_cohort.csv
                       CASF-clean         92       casf2016_clean_cohort.csv
  lp_edrscc_v2_cl123   CL3               733       the split's test set
                       CL3-ID60          454       cl123_test_novel60_cohort.csv
                       CL3-ID30          262       cl123_test_novel30_cohort.csv
  ..._ID{30,60}        the same three             train filtered of CL3-test homologs
  ..._IDTV{30,60}      the same three             train AND val filtered

exps/task1/baselines/<method>.csv holds one row per (split, test set, seed): n, pearson,
spearman, rmse, and the prediction file it came from. Another split (--splits) is scored on its own test set.
DSMBind predicts an energy whose sign is arbitrary, so its r and rho are reported as magnitudes
and its RMSE is left empty. Needs only numpy and scipy, so any baseline env runs it.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.adapters import BASELINES, Wide, per_seed_csv
from baselines.benchmark import V2, CL3, check_count, test_sets, pid_set, load_labels, load_split, expected
from src.paths import BASELINE_RESULTS as RESULTS, REPO
from src.metrics import regression

METHODS = list(BASELINES)


def sources(method, split, kind, archive=None, native_only=False):
    native = list(BASELINES[method].sources(split, kind))
    if not native or native_only:
        return native
    path = (archive or RESULTS) / "preds" / method / f"{split}_{kind}_seed{{seed}}.csv"
    saved = (path, per_seed_csv())
    return [saved] if archive else [*native, saved]


def read_predictions(source, reader, seeds=None):
    if isinstance(source, Wide):
        return {s: source.read(s) for s in source.seeds() if seeds is None or s in seeds}
    if "{seed}" not in str(source):
        return {0: reader(source)} if source.exists() else {}
    if seeds is None:
        prefix, suffix = source.name.split("{seed}")
        seeds = [
            int(token)
            for p in source.parent.glob(f"{prefix}*{suffix}")
            if (token := p.name.removeprefix(prefix).removesuffix(suffix)).isdigit()
        ]
    return {s: reader(path) for s in seeds if (path := Path(str(source).format(seed=s))).is_file()}


def score(pred, labels, keep, sign_free):
    pids = sorted(keep & pred.keys() & labels.keys())
    if len(pids) < 3:
        return {}
    metrics = regression([pred[p] for p in pids], [labels[p] for p in pids])
    if sign_free:
        metrics.update(pearson=abs(metrics["pearson"]), spearman=abs(metrics["spearman"]), rmse="")
    return metrics


def evaluate(method, labels, splits, seeds=None, output=RESULTS, archive=None, native_only=False):
    model = BASELINES[method]
    rows = []
    for split in splits:
        load_split(split)
        for kind, cohorts in test_sets(split).items():
            candidates = sources(method, split, kind, archive, native_only)
            filename = f"{split}_{kind}_seed{{seed}}.csv"
            seen = set()
            for source, reader in candidates:
                path = source.path if isinstance(source, Wide) else source
                src = str(path.relative_to(REPO) if path.is_relative_to(REPO) else path)
                for seed, pred in read_predictions(source, reader, model.seeds(seeds)).items():
                    if seed in seen:
                        continue
                    seen.add(seed)
                    for test_set, pid_file in cohorts:
                        cohort = pid_set(pid_file, split)
                        missing = cohort.intersection(labels).difference(pred)
                        if missing:
                            print(f"{method} {split} {test_set} seed={seed}: "
                                  f"{len(missing)} missing predictions", file=sys.stderr)
                        metrics = score(pred, labels, cohort, model.sign_free)
                        check_count(method, split, test_set, metrics.get("n", 0), len(cohort))
                        rows.append(dict(method=method, split=split, test_set=test_set, seed=seed,
                                         **metrics, source=src))
                    dest = output / "preds" / method / filename.format(seed=seed)
                    if Path(str(path).format(seed=seed)).resolve() != dest.resolve():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with dest.open("w", newline="") as fh:
                            w = csv.writer(fh)
                            w.writerow(["pid", "pred"])
                            w.writerows(sorted(pred.items()))
    return rows


FIELDS = ["method", "split", "test_set", "seed", "n", "pearson", "spearman", "rmse", "source"]
ROW_KEY = ("method", "split", "test_set", "seed")


def write_csv(method: str, rows: list, output=RESULTS) -> Path:
    """Merge `rows` into <method>.csv, keyed on (method, split, test_set, seed).

    One invocation scores only the --splits it was given. Opening the file "w" therefore dropped
    every row this method already had for every OTHER split -- scoring one split silently deleted
    the rest, and a run had to be repeated across all splits to get them back. Rows that collide on
    the key are replaced by the fresh ones; everything else in the file is carried through.
    """
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{method}.csv"

    def key(r):
        return tuple(str(r.get(k, "")) for k in ROW_KEY)

    fresh = {key(r) for r in rows}
    kept = []
    if path.exists():
        with path.open() as fh:
            kept = [r for r in csv.DictReader(fh) if key(r) not in fresh]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        for r in kept + list(rows):
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    return path


def summary(rows: list) -> str:
    order = ["FULL", "CL3", "CL3-ID60", "CL3-ID30", "CASF-nontrain", "CASF-clean"]
    lines = []
    for split, t in sorted(
        {(r["split"], r["test_set"]) for r in rows},
        key=lambda pair: (pair[0], order.index(pair[1]) if pair[1] in order else len(order)),
    ):
        sub = [r for r in rows if r["split"] == split and r["test_set"] == t]
        if not sub:
            continue

        def fmt(k):
            return (
                f"{np.mean([r[k] for r in sub]):.3f}±{np.std([r[k] for r in sub]):.3f}"
                if sub[0][k] != ""
                else "  n/a  "
            )

        lines.append(
            f"    {split} {t:<14}n={sub[0]['n']:<5} seeds={len(sub)}  r {fmt('pearson')}  "
            f"rho {fmt('spearman')}  RMSE {fmt('rmse')}"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", default="", help="comma-separated (default: all)")
    ap.add_argument("--splits", default=f"{V2},{CL3}", help="training splits to score")
    ap.add_argument("--list", action="store_true", help="print where each method's predictions are read")
    ap.add_argument("--seeds", help="comma-separated (default: discover available seeds)")
    ap.add_argument("--output-dir", type=Path, default=RESULTS)
    ap.add_argument("--archive", type=Path, help="read normalized preds/ from this results directory")
    ap.add_argument("--require-complete", action="store_true")
    ap.add_argument("--native-only", action="store_true", help="ignore earlier runs")
    args = ap.parse_args()
    if args.archive and args.native_only:
        ap.error("--archive and --native-only select different prediction sources")
    seeds = tuple(map(int, args.seeds.split(","))) if args.seeds else None
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] or METHODS
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        ap.error(f"unknown method(s) {unknown}; choose from {METHODS}")
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if args.list:
        for m in methods:
            print(m)
            for split in splits:
                for kind in ("test", "casf"):
                    for i, (source, _) in enumerate(sources(m, split, kind, args.archive, args.native_only)):
                        src = source.path if isinstance(source, Wide) else source
                        if src.is_relative_to(REPO):
                            src = src.relative_to(REPO)
                        print(f"  {split:<20} {kind:<5} {'' if i == 0 else '(archive) '}{src}")
        return 0

    if args.require_complete and not seeds:
        ap.error("--require-complete requires --seeds")
    labels = load_labels()
    failed = False
    for m in methods:
        try:
            rows = evaluate(
                m, labels, splits, seeds, args.output_dir, args.archive, native_only=args.native_only
            )
        except ValueError as exc:
            print(f"{m}: {exc}", file=sys.stderr)
            failed = True
            continue
        if seeds:
            missing = expected(BASELINES[m], splits, seeds) - {
                (r["split"], r["test_set"], r["seed"]) for r in rows
            }
            if missing:
                print(f"{m}: {len(missing)} missing scores: {sorted(missing)}")
                if args.require_complete:
                    failed = True
                    continue
        if not rows:
            print(f"{m}: no predictions found")
            failed = True
            continue
        path = write_csv(m, rows, args.output_dir)
        print(f"{m} -> {path}\n{summary(rows)}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
