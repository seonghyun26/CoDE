"""Gather every affinity result into one table: the baselines and our own encoders, side by side.

    python task1-affinity_regression/baselines/gather_table.py            # CL3, every split with data
    python task1-affinity_regression/baselines/gather_table.py --test-set FULL
    python task1-affinity_regression/baselines/gather_table.py --splits lp_edrscc_v2_cl123

Writes three files next to the per-method CSVs, all from the same aggregation so they cannot disagree:

    _table.csv    one row per (method, split, test set): n, seeds, mean and population std of r/rho/RMSE
    _table.json   the same, nested method -> split -> test set, for programmatic use
    _table.md     the printed table, as markdown

The baselines come from exps/task1/baselines/<method>.csv, which evaluate.py writes. Our
own encoders have no row there, so they are read from their own run outputs: a <run>/sixset.csv when
the probe wrote one, else the per-complex scatter dumps that dump_per_complex_predictions.py writes.
Seeds are aggregated with the POPULATION std (ddof=0), as the paper's tables do.

A method is reported at whatever seed count it actually has, and the count is a column -- the
zero-shot baselines (DSMBind, Nesso-1) never train, so they have one. They are marked in the table
rather than silently averaged as though they had five.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TASK = REPO / "task1-affinity_regression"
sys.path.insert(0, str(TASK))
from src.paths import BASELINE_RESULTS as BL, RESULTS  # noqa: E402

DISPLAY = {
    "aevplig": "AEV-PLIG", "bindnet": "BindNet", "bindnet_ft": "BindNet (pretrained)", "cheapnet": "CheapNet", "deepdta": "DeepDTA",
    "dsmbind": "DSMBind", "egnn": "EGNN (GET repo)", "egnn_td": "EGNN+noise",
    "geossl": "GeoSSL", "get": "GET", "hbgsa": "HBGSA", "honestaffinity": "HonestAffinity",
    "ipnet_frozen": "IPNet (frozen)", "ipnet_scratch": "IPNet (scratch)", "moltrans": "MolTrans",
    "nesso": "Nesso-1", "profsa": "ProFSA", "td_egnn": "EGNN", "td_egnn_enc": "EGNN + TargetDiff",
}
ZERO_SHOT = {"dsmbind", "nesso"}
SIGN_FREE = {"dsmbind"}
OURS = {
    "CoDE (CDG-v2, 100M)": ("CDG-v2", "scatter"),
    "CoDE (100M, clean corpus)": ("CoDE-100M-clean", "scatter"),
    "CoDE (100M, ID30 corpus)": ("CoDE-100M-ID30", "scatter"),
    "CoDE (100M, clean corpus, e50)": ("CoDE-100M-clean-e50", "scatter"),
    "CoDE (100M, ID30 corpus, e50)": ("CoDE-100M-ID30-e50", "scatter"),
    "CoE (100M, ID30 corpus, e50)": ("CoE-100M-ID30-e50", "scatter"),
    "CoE (41.5M clean, probe)": ("CoE-41.5M-clean", "scatter"),
    "CoE (41.5M, ID30 corpus)": ("CoE-41.5M-ID30", "scatter"),
    "CoE (41.5M, ID30 corpus, groupstats)": ("CoE-41.5M-ID30-groupstats", "scatter"),
    "CoE (100M, e20)": ("CoE-100M-e20", "scatter"),
    "CoDE (41.5M clean)": ("261009_ab7v2p1_clean", "sixset"),
    "CoE (41.5M clean)": ("261009_ab7v2p1_clean_coe", "sixset"),
    "CoDE (41.5M, ID30 corpus)": ("261106_ab7v2p1_clean_ID30", "sixset"),
}
READOUT = "mean"
METRICS = ("pearson", "spearman", "rmse")


def agg(values: list) -> dict:
    vals = [v for v in values if v is not None and v == v]
    if not vals:
        return {"mean": None, "std": None}
    return {"mean": round(statistics.mean(vals), 4),
            "std": round(statistics.pstdev(vals), 4)}


def read_csv(path: Path):
    with path.open(newline="") as source:
        yield from csv.DictReader(source)


def add_row(out, row, kind="ours"):
    """Keep each seed once and reject incompatible cohort sizes."""
    cell = out.setdefault(row["split"], {}).setdefault(row["test_set"], {
        "n": int(row["n"]), "seeds": set(), "kind": kind, **{m: [] for m in METRICS}
    })
    seed = row["seed"]
    if cell["n"] != int(row["n"]) or seed in cell["seeds"]:
        raise ValueError(f"Inconsistent or duplicate observation: {row}")
    cell["seeds"].add(seed)
    for metric in METRICS:
        value = row.get(metric)
        cell[metric].append(None if value in ("", "nan", None) else float(value))


def from_baselines() -> dict:
    out = {}
    for path in sorted(BL.glob("*.csv")):
        slug = path.stem
        if slug.startswith("_"):
            continue
        for row in read_csv(path):
            if "test_set" in row:
                add_row(out.setdefault(DISPLAY.get(slug, slug), {}), row,
                        "zero-shot" if slug in ZERO_SHOT else "trained")
    return out


def _scatter(folder: Path) -> dict:
    from src.metrics import regression
    out = {}
    for path in sorted(folder.glob("scatter_*_seed*.csv")):
        split, seed = path.stem.removeprefix("scatter_").rsplit("_seed", 1)
        rows = list(read_csv(path))
        if len({r["pid"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate complex in {path}")
        scores = regression([float(r["y_pred"]) for r in rows], [float(r["y_true"]) for r in rows])
        add_row(out, dict(split=split, test_set="CL3", seed=seed, **scores))
    return out


def _sixset(folder: Path) -> dict:
    out = {}
    for path in (folder / "sixset.csv", folder / "cl3_doubleclean.csv"):
        if path.exists():
            for row in read_csv(path):
                if row.get("readout") == READOUT and row.get("layer") == "0":
                    add_row(out, row)
    return out


def from_ours() -> dict:
    out: dict = {}
    for label, (folder, how) in OURS.items():
        path = RESULTS / folder
        if not path.exists():
            continue
        got = _scatter(path) if how == "scatter" else _sixset(path)
        if got:
            out[label] = got
    return out


def aggregate(data: dict) -> list:
    rows = []
    for method, by_split in data.items():
        for split, by_set in by_split.items():
            for test_set, cell in by_set.items():
                row = {"method": method, "split": split, "test_set": test_set,
                       "n": cell["n"], "n_seeds": len(cell["seeds"]), "kind": cell["kind"]}
                for m in METRICS:
                    a = agg(cell[m])
                    row[f"{m}_mean"], row[f"{m}_std"] = a["mean"], a["std"]
                rows.append(row)
    rows.sort(key=lambda r: (r["test_set"], r["split"], -rank_value(r)))

    return rows


def rank_value(row):
    return row["spearman_mean"] if row["spearman_mean"] is not None else float("-inf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-set", default="CL3")
    ap.add_argument("--splits", default="", help="comma-separated; default: every split that has data")
    ap.add_argument("--metric", default="spearman", choices=METRICS, help="which metric the printed table shows")
    ap.add_argument("--out-dir", type=Path, default=BL)
    args = ap.parse_args()
    dest = args.out_dir

    data = {**from_baselines(), **from_ours()}
    rows = aggregate(data)
    if not any(r["test_set"] == args.test_set for r in rows):
        ap.error(f"No results for {args.test_set}")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "_table.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    nested: dict = {}
    for r in rows:
        nested.setdefault(r["method"], {}).setdefault(r["split"], {})[r["test_set"]] = {
            k: v for k, v in r.items() if k not in ("method", "split", "test_set")}
    (dest / "_table.json").write_text(json.dumps(nested, indent=2) + "\n")

    splits = ([s.strip() for s in args.splits.split(",") if s.strip()]
              or sorted({r["split"] for r in rows if r["test_set"] == args.test_set},
                        key=lambda s: (len(s), s)))
    sel = [r for r in rows if r["test_set"] == args.test_set and r["split"] in splits]
    if not sel:
        ap.error("No rows for requested splits")
    methods = sorted({r["method"] for r in sel},
                     key=lambda m: -max(rank_value(r) for r in sel if r["method"] == m))
    head = ["method", "seeds"] + [s.replace("lp_edrscc_v2_cl123", "base").replace("base_", "") for s in splits]
    lines = [f"# {args.test_set}: {args.metric} (mean ± population std over seeds)", "",
             "| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for m in methods:
        cells = []
        seeds = ""
        for s in splits:
            hit = [r for r in sel if r["method"] == m and r["split"] == s]
            if not hit:
                cells.append("–")
                continue
            r = hit[0]
            seeds = str(r["n_seeds"]) + ("*" if r["kind"] == "zero-shot" else "")
            mean, std = r[f"{args.metric}_mean"], r[f"{args.metric}_std"]
            cells.append("–" if mean is None else (f"{mean:.3f} ± {std:.3f}" if r["n_seeds"] > 1 else f"{mean:.3f}"))
        lines.append("| " + " | ".join([m, seeds] + cells) + " |")
    lines += ["", "`*` zero-shot: never trains, so the split cannot change its predictions.",
              f"n = {max(r['n'] for r in sel)} complexes."]
    (dest / "_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {dest / '_table.csv'}, _table.json, _table.md "
          f"({len(rows)} rows, {len(data)} methods)")


if __name__ == "__main__":
    main()
