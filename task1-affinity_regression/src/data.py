"""LP-PDBBind labels and the frozen splits: train / val / test arrays for one feature cache.

build_dataset() joins a {pid: feature} cache with the pK labels and a split's pid -> train/val/test
map from voxbind/splits (each scheme verified against its frozen sha256).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from . import _threads  # noqa: F401  (before numpy and torch: caps their CPU threads)

import numpy as np
import pandas as pd
import torch


def load_lp_index(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.rename(columns={"Unnamed: 0": "pdb_id", "value": "pK"})
    df["pdb_id"] = df["pdb_id"].str.lower()
    return df


FROZEN_SPLIT_SCHEMES = {
    "lp_edrscc":    "lp_edrscc_v2",
    "lp_edrscc_v2": "lp_edrscc_v2",
    "lp_edrscc_v2_cl123": "lp_edrscc_v2_cl123",
    "lp_edrscc_v2_cl1":  "lp_edrscc_v2_cl1",
    "lp_edrscc_v2_cl12": "lp_edrscc_v2_cl12",
    "lp_edrscc_v2_ID30": "lp_edrscc_v2_ID30",
    "lp_edrscc_v2_ID60": "lp_edrscc_v2_ID60",
    "lp_edrscc_v2_cl123_ID30": "lp_edrscc_v2_cl123_ID30",
    "lp_edrscc_v2_cl123_ID60": "lp_edrscc_v2_cl123_ID60",
    "lp_edrscc_v2_cl123_IDTV30": "lp_edrscc_v2_cl123_IDTV30",
    "lp_edrscc_v2_cl123_IDTV60": "lp_edrscc_v2_cl123_IDTV60",
}


def load_frozen_split_map(split_flag: str) -> tuple[dict[str, str], str]:
    """(pid -> 'train'/'val'/'test', scheme_name) from the frozen manifest for `split_flag`."""
    from voxbind.splits import load_split
    scheme = FROZEN_SPLIT_SCHEMES[split_flag]
    sp = load_split(scheme)
    return {p: s for s in ("train", "val", "test") for p in sp[s]}, scheme


def build_dataset(
    features: dict[str, torch.Tensor],
    lp_df: pd.DataFrame,
    drop_covalent: bool,
    cl1_only: bool,
    target_map: Optional[dict[str, float]] = None,
    split_map: Optional[dict[str, str]] = None,
) -> dict:
    """Build train/val/test splits keyed by LP_PDBBind 'new_split'.

    Returns dict with X, y, pid for each split (numpy arrays). The regression target
    is LP_PDBBind pK by default; pass `target_map` (pdb_id -> value) to regress an
    alternative target (e.g. protein-ligand H-bond count) on the identical splits/
    filters — complexes absent from the map are dropped (they have no label).
    """
    if split_map is not None:
        ymap = (target_map if target_map is not None
                else {p: v for p, v in zip(lp_df["pdb_id"], lp_df["pK"]) if pd.notna(v)})
        from voxbind.splits import check_local_availability
        usable = {p for p in features if p in ymap}
        dim = len(next(iter(features.values()))) if features else 512
        split_data = {}
        for split in ("train", "val", "test"):
            want = [p for p, s in split_map.items() if s == split]
            avail = check_local_availability(want, usable, label=split,
                                             warn=lambda m: print("    " + m))
            pids = avail["used"]
            X = (np.stack([features[p].numpy() for p in pids]).astype(np.float32)
                 if pids else np.empty((0, dim), np.float32))
            y = np.asarray([ymap[p] for p in pids], dtype=np.float32)
            split_data[split] = {"X": X, "y": y, "pid": pids,
                                  "content_hash": avail["content_hash"],
                                  "n_frozen": avail["n_expected"]}
        return split_data

    df = lp_df.copy()
    if drop_covalent:
        df = df[~df["covalent"].astype(bool)]
    if cl1_only:
        df = df[df["CL1"].astype(bool)]
    df = df[df["pdb_id"].isin(features.keys())]
    df = df[df["new_split"].isin(["train", "val", "test"])]
    if target_map is None:
        df = df.dropna(subset=["pK"])
        ycol = "pK"
    else:
        df = df.assign(_target=df["pdb_id"].map(target_map)).dropna(subset=["_target"])
        ycol = "_target"

    split_data: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        sub  = df[df["new_split"] == split]
        pids = sub["pdb_id"].tolist()
        X    = np.stack([features[p].numpy() for p in pids]).astype(np.float32)
        y    = sub[ycol].astype(np.float32).to_numpy()
        split_data[split] = {"X": X, "y": y, "pid": pids}
    return split_data
