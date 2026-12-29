"""make_bindnet_data.py — build BindNet LBA `.npy` files for a frozen voxbind split.

BindNet's LBADataset (unimol/data/LBA_dataset.py) loads a per-split numpy dict:
    {data}_{split}.npy  ->  {
        'index'      : [0..N-1],
        'num_atoms'  : [N]            total heavy atoms (pocket + ligand),
        'pocket_atoms':[N]            # pocket atoms,
        'ligand_atoms':[N]            # ligand atoms,
        'charges'    : object[N]      per-complex atomic numbers, POCKET first then LIGAND,
        'positions'  : object[N]      per-complex (num_atoms, 3) coords, same order,
        'neglog_aff' : [N]            pK label,
    }
The model tokenizes charges->element->dict (dict_protein {C,N,O,S,H}, dict_ligand broad).

We read structures from OUR tree (same as the ProFSA baseline: {pid}_pocket.pdb +
{pid}_ligand.sdf/mol2), keep heavy atoms, crop the pocket to the 256 nearest atoms to the
ligand (BindNet/ProFSA effective pocket patch), label with LP_PDBBind pK, and bucket by the
frozen split. Identical structures/labels to the GET & ProFSA baselines for comparability.

Run in the `bindnet` (or `profsa`) conda env:
    python make_bindnet_data.py --split lp_edrscc_v2 --out_dir ../data/edrscc/lba
"""
import os
import sys
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from datasource import LP_CSV, STRUCT_BASES, data_dir  # noqa: E402
BINDNET_DATA = data_dir("bindnet")
BINDNET_ROOT = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(BINDNET_ROOT)))          # VoxBind/
LP = LP_CSV
POCKET_ELEMS = {"C", "N", "O", "S"}          # dict_protein heavy atoms
PT = Chem.GetPeriodicTable()
MAX_POCKET = 256                              # crop pocket to N nearest heavy atoms to ligand


def resolve(pid):
    for base in STRUCT_BASES:
        d = os.path.join(base, pid)
        pocket = os.path.join(d, f"{pid}_pocket.pdb")
        sdf = os.path.join(d, f"{pid}_ligand.sdf")
        mol2 = os.path.join(d, f"{pid}_ligand.mol2")
        if os.path.exists(pocket) and (os.path.exists(sdf) or os.path.exists(mol2)):
            return pocket, sdf, mol2
    return None, None, None


def load_ligand(sdf, mol2):
    if os.path.exists(sdf):
        m = next(iter(Chem.SDMolSupplier(sdf, sanitize=True, removeHs=True)), None)
        if m is None:
            m = next(iter(Chem.SDMolSupplier(sdf, sanitize=False, removeHs=True)), None)
            if m is not None:
                try:
                    Chem.SanitizeMol(m)
                except Exception:
                    pass
        if m is not None and m.GetNumConformers() > 0:
            return m
    if os.path.exists(mol2):
        m = Chem.MolFromMol2File(mol2, sanitize=True) or Chem.MolFromMol2File(mol2, sanitize=False)
        if m is not None and m.GetNumConformers() > 0:
            return m
    return None


def parse_pocket(pocket_pdb):
    """Heavy protein atoms (C,N,O,S) from the pocket pdb -> (z[list], coords[M,3])."""
    z, coords = [], []
    with open(pocket_pdb) as f:
        for line in f:
            if line[:4] != "ATOM" and line[:6] != "HETATM":
                continue
            name = line[12:16].strip()
            if name.startswith("H") or (len(name) > 1 and name[0].isdigit() and name[1] == "H"):
                continue
            elem = line[76:78].strip() or name[0]
            elem = elem[0].upper() + elem[1:].lower() if len(elem) > 1 else elem.upper()
            if elem not in POCKET_ELEMS:
                continue
            try:
                x, y, zc = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            z.append(PT.GetAtomicNumber(elem)); coords.append([x, y, zc])
    return np.array(z, dtype=np.int64), np.array(coords, dtype=np.float32)


def build_entry(pid, pK):
    pocket, sdf, mol2 = resolve(pid)
    if pocket is None:
        return None, "no_structure"
    mol = load_ligand(sdf, mol2)
    if mol is None:
        return None, "ligand_none"
    conf = mol.GetConformer()
    lig_z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64)
    lig_pos = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                        for i in range(mol.GetNumAtoms())], dtype=np.float32)
    if len(lig_z) == 0:
        return None, "empty_ligand"
    poc_z, poc_pos = parse_pocket(pocket)
    if len(poc_z) == 0:
        return None, "empty_pocket"
    # crop pocket to the MAX_POCKET nearest heavy atoms to any ligand atom
    if len(poc_z) > MAX_POCKET:
        d2 = ((poc_pos[:, None, :] - lig_pos[None, :, :]) ** 2).sum(-1).min(axis=1)
        keep = np.argsort(d2)[:MAX_POCKET]
        keep.sort()
        poc_z, poc_pos = poc_z[keep], poc_pos[keep]
    charges = np.concatenate([poc_z, lig_z])                 # pocket first, ligand second
    positions = np.concatenate([poc_pos, lig_pos]).astype(np.float32)
    entry = {
        "charges": charges,
        "positions": positions,
        "pocket_atoms": int(len(poc_z)),
        "ligand_atoms": int(len(lig_z)),
        "num_atoms": int(len(charges)),
        "neglog_aff": float(pK),
    }
    return entry, "ok"


def save_split(entries, out_prefix, split):
    data = {
        "index": np.arange(len(entries)),
        "num_atoms": np.array([e["num_atoms"] for e in entries], dtype=np.int64),
        "pocket_atoms": np.array([e["pocket_atoms"] for e in entries], dtype=np.int64),
        "ligand_atoms": np.array([e["ligand_atoms"] for e in entries], dtype=np.int64),
        "charges": np.array([e["charges"] for e in entries] + [None], dtype=object)[:-1],
        "positions": np.array([e["positions"] for e in entries] + [None], dtype=object)[:-1],
        "neglog_aff": np.array([e["neglog_aff"] for e in entries], dtype=np.float32),
    }
    path = f"{out_prefix}_{split}.npy"
    np.save(path, data, allow_pickle=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="lp_edrscc_v2")
    ap.add_argument("--out_dir", default=os.path.join(BINDNET_DATA, "edrscc"))
    ap.add_argument("--prefix", default="lba", help="npy filename prefix (LBA_data points here)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    split_csv = os.path.join(REPO, "voxbind", "splits", f"{args.split}.csv")
    sp = pd.read_csv(split_csv); sp["pid"] = sp["pid"].astype(str).str.lower()
    lp = pd.read_csv(LP).rename(columns={"Unnamed: 0": "pid", "value": "pK"})
    lp["pid"] = lp["pid"].astype(str).str.lower()
    pk = dict(zip(lp["pid"], lp["pK"]))
    split_map = dict(zip(sp["pid"], sp["split"]))

    os.makedirs(args.out_dir, exist_ok=True)
    out_prefix = os.path.join(args.out_dir, args.prefix)
    buckets = {"train": [], "valid": [], "test": []}
    # An entry carries no pid, so the only record of which complex each npy row is, is this append
    # order. split_inference.py and extract_cls_frozen.py read it back from <prefix>_test_pids.txt.
    bucket_pids = {"train": [], "valid": [], "test": []}
    name_map = {"train": "train", "val": "valid", "test": "test"}
    fails = {}
    pids = list(sp["pid"])
    if args.limit:
        pids = pids[:args.limit]

    for i, pid in enumerate(pids):
        if pid not in pk or not np.isfinite(pk[pid]):
            fails[pid] = "no_label"; continue
        e, status = build_entry(pid, pk[pid])
        if e is None:
            fails[pid] = status; continue
        buckets[name_map[split_map[pid]]].append(e)
        bucket_pids[name_map[split_map[pid]]].append(pid)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(pids)} ok={sum(len(v) for v in buckets.values())}", flush=True)

    for split in ("train", "valid", "test"):
        path = save_split(buckets[split], out_prefix, split)
        print(f"{split}: {len(buckets[split])} -> {path}")
    pids_path = f"{out_prefix}_test_pids.txt"
    with open(pids_path, "w") as fh:
        fh.write("".join(f"{p}\n" for p in bucket_pids["test"]))
    print(f"test pids: {len(bucket_pids['test'])} -> {pids_path}")
    print(f"failures {len(fails)}: {dict(Counter(fails.values()))}")
    print(f"LBA_data = {out_prefix}")


if __name__ == "__main__":
    main()
