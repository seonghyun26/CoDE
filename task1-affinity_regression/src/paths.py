"""Where task 1 reads its data and writes its results.

Every task 1 script takes its folders from here, so the layout lives in one place:

    dataset/data/pdbbind/features/    FEATURES: one frozen-feature cache per encoder, epoch and readout
    exps/task1/           RESULTS (git-ignored)
        baselines/<method>.csv        one row per split, test set and seed (task1-affinity_regression/baselines/evaluate.py)
        baselines/preds/<method>/     the predictions those rows score
        casf/                         CASF-2016, novelty and LBA scores across methods (task1-affinity_regression/baselines/casf/)
        probe/                        per-run CSVs of the retired probe.py probe and finetune
        <run>/<data>.{csv,json}       one encoder on one data config's test sets (main.py)

Standard library only.
"""
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
REPO = TASK.parent
BASE = TASK / "baselines"
MMSEQS = BASE / "_tools/mmseqs/bin/mmseqs"
SPLITS = REPO / "voxbind" / "splits"
PDBBIND = REPO / "dataset" / "data" / "pdbbind"
LP_CSV = PDBBIND / "raw" / "LP_PDBBind.csv"
FEATURES = PDBBIND / "features"

RESULTS = REPO / "exps" / "task1"
NATIVE = RESULTS / "native"
BASELINE_RESULTS = RESULTS / "baselines"
CASF_RESULTS = RESULTS / "casf"
PROBE_RESULTS = RESULTS / "probe"
