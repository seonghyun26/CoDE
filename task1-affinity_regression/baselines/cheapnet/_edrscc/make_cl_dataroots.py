"""make_cl_dataroots.py — CL-variant data roots that REUSE lp_edrscc_v2's built graphs.

The lp_edrscc_v2_cl{1,12,123} splits are exact subsets of lp_edrscc_v2 with identical
split assignments and identical 5 A pockets — so their CheapNet graphs are byte-identical
to v2's. Instead of re-running pymol/obabel for each, we build a lightweight data root per
variant: {train,valid,test} bucket dirs are SYMLINKS into data_lp_edrscc_v2/, and each gets
a subset {bucket}.csv (only the CL pids that were actually built in v2). meta.json is copied
from v2 (same architecture — num_clusters [28,157], max_num — kept constant across the
comparison so only the data-cleaning level varies).

    bash cheappy make_cl_dataroots.py
"""
import os
import csv
import json

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from datasource import SPLITS_DIR as SPLITS, data_dir               # noqa: E402
DATA = data_dir("cheapnet")
V2 = "data_lp_edrscc_v2"
BUCKET = {"train": "train", "val": "valid", "test": "test"}        # voxbind split -> CheapNet dir
VARIANTS = ["lp_edrscc_v2_cl1", "lp_edrscc_v2_cl12", "lp_edrscc_v2_cl123"]


def main():
    import shutil
    import argparse
    ap = argparse.ArgumentParser(description="views of the lp_edrscc_v2 data for other splits")
    ap.add_argument("--splits", nargs="+", default=VARIANTS)
    splits = ap.parse_args().splits
    # labels of complexes actually built in v2, per bucket
    v2rows = {}
    for b in ("train", "valid", "test"):
        v2rows[b] = {r["pdbid"]: r["-logKd/Ki"]
                     for r in csv.DictReader(open(os.path.join(DATA, V2, f"{b}.csv")))}
    v2meta = json.load(open(os.path.join(DATA, V2, "meta.json")))

    for split in splits:
        droot = os.path.join(DATA, f"data_{split}")
        os.makedirs(droot, exist_ok=True)
        clmap = {r["pid"].lower(): r["split"]
                 for r in csv.DictReader(open(os.path.join(SPLITS, f"{split}.csv")))}
        counts, dropped = {}, {}
        for sp, bucket in BUCKET.items():
            link = os.path.join(droot, bucket)
            if not os.path.lexists(link):
                shutil.copytree(os.path.join(DATA, V2, bucket), link, copy_function=os.link)
            want = [p for p, s in clmap.items() if s == sp]
            rows = sorted((p, v2rows[bucket][p]) for p in want if p in v2rows[bucket])
            with open(os.path.join(droot, f"{bucket}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["pdbid", "-logKd/Ki"])
                w.writerows(rows)
            counts[bucket] = len(rows)
            dropped[bucket] = len(want) - len(rows)     # CL pids not built in v2
        meta = dict(v2meta)
        meta["split"] = split
        meta["counts"] = counts
        meta["reuses"] = V2
        meta["num_clusters_note"] = "reused from lp_edrscc_v2 (exact subset; identical graphs)"
        json.dump(meta, open(os.path.join(droot, "meta.json"), "w"), indent=2)
        print(f"{split:22s} counts={counts}  dropped(not-built-in-v2)={dropped}")


if __name__ == "__main__":
    main()
