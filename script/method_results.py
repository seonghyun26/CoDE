"""Export the recorded and re-evaluated affinity runs as uniform per-method CSVs."""

import argparse
import csv
import hashlib
import math
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "task1-affinity_regression"))
from baselines import gather_table as gather
from analysis.paper_tables import ENCODERS, METRICS, SPLITS, observations
from src.paths import RESULTS

PUBLISHED_KEYS_SHA256 = "feaca5bb09772b469fa15f348181c5970c5a2b3cf0697c2cc4a0cb95eba8d6c7"
OUTPUT = ROOT / "results/task1-affinity/methods"
IDS = {label: slug for slug, label in gather.DISPLAY.items()}
ARCHIVE_IDS = {
    "AEV": "aevplig", "DSMBind_zeroshot": "dsmbind", "IPNet_retrain": "ipnet_scratch",
    "EGNN_TD": "egnn_td", "EGNN": "egnn", "CoE + D recon": "coe_d_recon",
    "Without D": "code_without_d", "Without G": "code_without_g",
    "Noisy D,G": "code_noisy_dg", "Occupancy gradient": "code_occupancy_gradient",
}
CASF_KEYS = {label: key for key, label in ENCODERS.items()}
SPLIT_IDS = {key: "lp_edrscc_v2" + ("" if short == "v2" else "_" + short)
             for key, short in SPLITS.items()}
SPLIT_IDS["CASF-clean"] = SPLIT_IDS["FULL"]
STATS = [f"{metric}_{suffix}" for metric in METRICS for suffix in ("mean", "std")]
FIELDS = ["method", "variant", "source", "split", "test_set", "n", "n_seeds", *STATS]


UNRECORDED_COUNTS = {
    "n": {("cheapnet", cohort) for cohort in ("FULL", "CL1", "CL2", "CL3")} | {("bindnet", "CL3")},
    "n_seeds": {(method, cohort) for method in ("code", "coe") for cohort in ("FULL", "CL3")}
               | {(method, "CL3") for method in ("coe_d_recon", "code_without_d", "code_without_g",
                                                "code_noisy_dg", "code_occupancy_gradient")},
}


def counts(path, method, cohort):
    if path.suffix == ".csv":
        rows = [r for p in path.parent.glob(path.name) for r in gather.read_csv(p)]
        sizes = {r.get("n_test_eff") or r.get("n_test") for r in rows}
        return sizes.pop() if len(sizes) == 1 else None, len(rows)
    record = json.loads(path.read_text())
    if cohort == "CASF-clean":
        record = record[CASF_KEYS.get(method, method)]["clean"]
    elif cohort in record:
        record = record[cohort]
    seeds = record.get("seeds")
    if isinstance(seeds, list):
        seeds = len(seeds)
    if method in ("DSMBind_zeroshot", "Nesso"):
        seeds = 1
    return record.get("n_test") or record.get("n"), seeds


def recorded():
    rows = {}
    for table, cohort, name, metric, pair, path in observations():
        if table == 2 and name in ("CoDE", "CoE"):
            continue
        key = name, cohort
        if key not in rows:
            method = ARCHIVE_IDS.get(name, name.lower().replace(" ", "_"))
            n, seeds = counts(path, name, cohort)
            rows[key] = dict(method=method, variant=gather.DISPLAY.get(method, name), source="recorded",
                             split=SPLIT_IDS[cohort], test_set=cohort, n=n, n_seeds=seeds)
        rows[key][metric + "_mean"], rows[key][metric + "_std"] = pair
    return list(rows.values())


def evaluated():
    data = {**gather.from_baselines(), **gather.from_ours()}
    for row in gather.aggregate(data):
        label = row["method"]
        method = label.split()[0].lower() if label in gather.OURS else IDS[label]
        yield {**row, "method": method, "variant": label, "source": "evaluated"}


def inventory(directory):
    index = {}
    for path in sorted(directory.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"Unexpected columns in {path}")
            for row in reader:
                key = tuple(row[k] for k in FIELDS[:5])
                if not all(key) or path.stem != key[0] or key in index or None in row:
                    raise ValueError(f"Invalid or duplicate result in {path}: {key}")
                required = STATS[:4] if key[0] in gather.SIGN_FREE else STATS
                if not all(row[k] for k in required):
                    raise ValueError(f"Missing metrics for {key}")
                for field, minimum in (("n", 3), ("n_seeds", 1)):
                    value = row[field]
                    if (value == "" and row["source"] == "recorded"
                            and (row["method"], row["test_set"]) in UNRECORDED_COUNTS[field]):
                        continue
                    if not value or not value.isdecimal() or int(value) < minimum:
                        raise ValueError(f"Invalid {field} for {key}")
                for k in STATS:
                    value = row[k]
                    if value is None or (value and not math.isfinite(float(value))):
                        raise ValueError(f"Invalid {k} for {key}")
                    if value and k in ("pearson_mean", "spearman_mean") and abs(float(value)) > 1:
                        raise ValueError(f"Out-of-range {k} for {key}")
                    if value and (k.endswith("_std") or k == "rmse_mean") and float(value) < 0:
                        raise ValueError(f"Negative {k} for {key}")
                index[key] = row
    return index


def verify(directory):
    rows = inventory(directory)
    methods = {key[0] for key in rows}
    if len(methods) != 28 or len(rows) != 340 or len(list(directory.glob("*.csv"))) != 28:
        raise ValueError(f"Expected 340 published rows in 28 methods, found {len(rows)} in {len(methods)}")
    keys = json.dumps(sorted(rows), separators=(",", ":")).encode()
    if hashlib.sha256(keys).hexdigest() != PUBLISHED_KEYS_SHA256:
        raise ValueError("Published method, variant, source, split or test set differs")
    return rows


def export(rows, dest):
    original = verify(dest) if any(dest.glob("*.csv")) else verify(OUTPUT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp)
        write_tables(rows, staging)
        updated = inventory(staging)
        missing = original.keys() - updated.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} published results, including {min(missing)}")
        for key, old in original.items():
            for field in FIELDS[5:]:
                if old[field] and not updated[key][field]:
                    raise ValueError(f"Missing {field} for {key}")
            for field in ("n", "n_seeds"):
                if old[field] and int(updated[key][field]) < int(old[field]):
                    raise ValueError(f"Reduced {field} for {key}")
        if updated.keys() != original.keys():
            raise ValueError("Unexpected additional rows in archived results")
        dest.mkdir(exist_ok=True)
        for path in staging.glob("*.csv"):
            path.replace(dest / path.name)
    print(f"Exported {len(updated)} rows to {dest}")


def write_tables(rows, dest):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in FIELDS[:5])
        if key in seen:
            raise ValueError(f"Duplicate result {key}")
        seen.add(key)
        formatted = {k: row.get(k) for k in FIELDS}
        if row["method"] in gather.SIGN_FREE:
            formatted["rmse_mean"] = formatted["rmse_std"] = None
        for k in STATS:
            if formatted[k] is not None:
                formatted[k] = f"{formatted[k]:.4f}"
        groups[row["method"]].append(formatted)
    for method, group in sorted(groups.items()):
        group.sort(key=lambda r: (r["source"] != "recorded", r["variant"], r["split"],
                                  r["test_set"].startswith("CASF"), r["test_set"]))
        with (dest / f"{method}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(group)


def main():
    parser = argparse.ArgumentParser(description="Check the bundled affinity CSVs or rebuild from archived runs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--method", help="print one bundled CSV, e.g. deepdta")
    mode.add_argument("--rebuild", action="store_true", help="replace CSVs from complete exps/task1 archives")
    args = parser.parse_args()
    try:
        if args.rebuild:
            if not (RESULTS / "probe").is_dir():
                parser.error(f"Rebuild needs archived runs in {RESULTS}. Omit --rebuild to check the bundled CSVs.")
            export([*recorded(), *evaluated()], OUTPUT)
        else:
            rows = verify(OUTPUT)
            if args.method is None:
                print(f"Verified {len(rows)} rows in 28 method CSVs under {OUTPUT}")
            elif args.method in {key[0] for key in rows}:
                sys.stdout.write((OUTPUT / f"{args.method}.csv").read_text(encoding="utf-8"))
            else:
                parser.error(f"Unknown method {args.method}. See {OUTPUT}")
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
