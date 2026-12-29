"""Dump full-CASF per-PID predictions for the two IPNet baselines.

Both models use the same LP-PDBBind train/validation protocol as ``run_frozen.py``
and ``run_retrain.py``.  This utility differs only by retaining the per-complex
predictions needed for protein-similarity re-scoring.
"""

import argparse
import csv
import os
import sys

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from _edrscc.common import DATA  # noqa: E402
sys.path.insert(0, os.path.dirname(HERE))

from _edrscc.common import load_lp_labels, load_split, train_head  # noqa: E402
from _edrscc.run_frozen import SEEDS, stack  # noqa: E402
from _edrscc.run_retrain import train_one, predict, valid_pids  # noqa: E402

CASF_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "exps", "task1", "casf"))
CASF_CSV = os.path.abspath(os.path.join(HERE, "..", "..", "..", "voxbind",
                                        "splits", "casf2016_eval.csv"))


def casf_labels():
    frame = pd.read_csv(CASF_CSV)
    frame["pid"] = frame["pid"].astype(str).str.lower()
    return frame["pid"].tolist(), dict(zip(frame["pid"], frame["pK"]))


def write(seed, tag, pids, pred, labels):
    os.makedirs(CASF_DIR, exist_ok=True)
    path = os.path.join(CASF_DIR, f"{tag}_casf2016_preds_seed{seed}.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pid", "pred", "y"])
        writer.writerows((pid, float(value), float(labels[pid]))
                         for pid, value in zip(pids, pred))
    print(f"{tag} seed{seed}: n={len(pids)} -> {path}", flush=True)


def frozen(dev, pids, labels, split, seeds):
    bundle = torch.load(os.path.join(DATA, "feats_all.pt"), weights_only=False)
    feats = bundle["feats"]
    lp_labels = load_lp_labels()
    xtr, ytr, _ = stack(split["train"], feats, lp_labels)
    xva, yva, _ = stack(split["val"], feats, lp_labels)
    xte, _, keep = stack(pids, feats, labels)
    for seed in seeds:
        model, _ = train_head(xtr, ytr, xva, yva, seed, dev)
        model.eval()
        with torch.no_grad():
            pred = model(torch.as_tensor(xte, dtype=torch.float32, device=dev)).cpu().numpy()
        write(seed, "IPNet_frozen", keep, pred, labels)


def scratch(dev, pids, labels, split, seeds):
    tensors = torch.load(os.path.join(DATA, "tensors_all.pt"), weights_only=False)["tensors"]
    lp_labels = load_lp_labels()
    train = valid_pids(split["train"], tensors, lp_labels)
    valid = valid_pids(split["val"], tensors, lp_labels)
    keep = valid_pids(pids, tensors, labels)
    for seed in seeds:
        model, _, _ = train_one(train, valid, tensors, lp_labels, seed, dev)
        pred, _ = predict(model, keep, tensors, labels, dev)
        write(seed, "IPNet_scratch", keep, pred, labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("frozen", "scratch", "both"), default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pids, labels = casf_labels()
    split = load_split("lp_edrscc_v2")
    if args.only in ("frozen", "both"):
        frozen(dev, pids, labels, split, args.seeds)
    if args.only in ("scratch", "both"):
        scratch(dev, pids, labels, split, args.seeds)


if __name__ == "__main__":
    main()
