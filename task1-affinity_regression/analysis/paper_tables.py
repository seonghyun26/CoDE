"""Collect the published affinity runs separately from the later ID30 probes."""

import csv
import json
from statistics import mean, pstdev

from src.paths import NATIVE, CASF_RESULTS, PROBE_RESULTS

METRICS = ("pearson", "spearman", "rmse")
# The same method identifiers occur in the CASF bootstrap archive.
BASELINES = {
    "DeepDTA": "dta/result/DeepDTA_{split}",
    "MolTrans": "dta/result/MolTrans_{split}",
    "HonestAffinity": "honestaffinity/results/results_{split}",
    "Nesso": "nesso/_edrscc/results_Nesso_{split}",
    "HBGSA": "hbgsa/results/hbgsa_{short}",
    "EGNN": "get/_edrscc/results_EGNN_{short}",
    "EGNN_TD": "get/_edrscc/results_EGNN_TD_{short}",
    "GET": "get/_edrscc/results_GET_{short}",
    "CheapNet": "cheapnet/_edrscc/results_{split}",
    "IPNet_retrain": "ipdiff/_edrscc/results_IPNet_retrain_{split}",
    "IPNet_frozen": "ipdiff/_edrscc/results_IPNet_frozen_{split}",
    "AEV": "aevplig/results/aevplig_{split}",
    "DSMBind_zeroshot": "dsmbind/results/dsmbind_zeroshot_{split}",
    "BindNet": "bindnet/_edrscc/results_{split}",
    "ProFSA": "profsa/results/profsa_{split}",
}
DESIGN = {
    "CoDE": "silutab_cdg_e25",
    "CoE": "silutab_coords_e10",
    "CoE + D recon": "silutab_drecon_e30",
    "Without D": "silutab_cg_e15",
    "Without G": "cdchamp_silu_probe_e30",
    "Noisy D,G": "silutab_noisy_e49",
    "Occupancy gradient": "occgrad_silu_probe_e15",
}
ENCODERS = {
    "C_scratch": "CoE scratch",
    "C_100m_mask075_coords": "CoE",
    "CDG_scratch": "CoDE scratch",
    "CDG_v2": "CoDE",
}
SPLITS = {"FULL": "v2", "CL3": "cl123", "CL1": "cl1", "CL2": "cl12"}


def metric_pair(record, metric):
    for key in ("mean_std", "per_seed_mean_std"):
        if key in record:
            return record[key]["test_" + metric]
    value = record[metric]
    if isinstance(value, dict):
        return value["mean"], value["std"]
    return value


def probe_scores(paths, n_seeds):
    rows = []
    for path in paths:
        with path.open(newline="") as source:
            rows.extend(csv.DictReader(source))
    if sorted(int(r["seed"]) for r in rows) != list(range(n_seeds)):
        raise ValueError(f"Expected seeds 0 through {n_seeds - 1} in {paths}")
    for metric in METRICS:
        values = [float(row["test_" + metric]) for row in rows]
        yield metric, (mean(values), pstdev(values))


def observations():
    """Yield one measured statistic with its source and published table key."""
    for cohort, short in SPLITS.items():
        table = 1 if cohort in ("FULL", "CL3") else 7
        split = "lp_edrscc_v2" + ("" if short == "v2" else "_" + short)
        for method, pattern in BASELINES.items():
            path = NATIVE / (pattern.format(split=split, short=short) + ".json")
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            for metric in METRICS:
                if method == "DSMBind_zeroshot" and metric == "rmse":
                    continue
                yield table, cohort, method, metric, metric_pair(record, metric), path
        if table == 7:
            probes = {
                "CoDE": (f"probe_results_e25_v5_{split}split_260806_cdg_100m_v2_ep100_e25.csv", 3),
                "CoE": (
                    f"probe_results_e49_v5_{split}split_260723_ar_cvit_100m_v2_mask075_coords.csv",
                    5,
                ),
            }
            for method, (filename, count) in probes.items():
                path = PROBE_RESULTS / filename
                for metric, pair in probe_scores([path], count):
                    yield table, cohort, method, metric, pair, path

    for method, run in (("CoDE scratch", "260917_scratch"), ("CoE scratch", "260919_scratch_coords")):
        pattern = f"res_{run}_FULL_min10_g[4-7].csv"
        for metric, pair in probe_scores(sorted(PROBE_RESULTS.glob(pattern)), 5):
            yield 1, "FULL", method, metric, pair, PROBE_RESULTS / pattern

    for method, name in DESIGN.items():
        path = PROBE_RESULTS / (name + ".json")
        record = json.loads(path.read_text())
        for metric in METRICS:
            yield 2, "CL3", method, metric, record["CL3"][metric], path
            if method in ("CoDE", "CoE"):
                for cohort in ("FULL", "CL3"):
                    yield 1, cohort, method, metric, record[cohort][metric], path

    path = CASF_RESULTS / "casf_bootstrap_ci.json"
    archive = json.loads(path.read_text())
    for key in [*BASELINES, *ENCODERS]:
        clean = archive[key]["clean"]
        for metric in METRICS:
            if metric in clean and clean[metric]:
                yield 8, "CASF-clean", ENCODERS.get(key, key), metric, metric_pair(clean, metric), path
