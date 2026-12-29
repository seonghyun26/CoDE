"""make_casf_data.py — build BindNet LBA .npy for CASF-2016 evaluation.

Reads casf2016_eval.csv (pid, in_v2train, pK) and builds a single test .npy
using the same structure resolution + pocket crop logic as make_bindnet_data.py.

Usage (bindnet env):
    python make_casf_data.py
    python make_casf_data.py --out /path/to/lba  # saves lba_casf.npy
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
BINDNET_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(BINDNET_ROOT))
from datasource import CASF_CSV, STRUCT_BASES, data_dir        # noqa: E402
POCKET_ELEMS = {"C", "N", "O", "S"}
PT = Chem.GetPeriodicTable()
MAX_POCKET = 256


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
    if len(poc_z) > MAX_POCKET:
        d2 = ((poc_pos[:, None, :] - lig_pos[None, :, :]) ** 2).sum(-1).min(axis=1)
        keep = np.argsort(d2)[:MAX_POCKET]
        keep.sort()
        poc_z, poc_pos = poc_z[keep], poc_pos[keep]
    charges = np.concatenate([poc_z, lig_z])
    positions = np.concatenate([poc_pos, lig_pos]).astype(np.float32)
    entry = {
        "charges": charges,
        "positions": positions,
        "pocket_atoms": int(len(poc_z)),
        "ligand_atoms": int(len(lig_z)),
        "num_atoms": int(len(charges)),
        "neglog_aff": float(pK),
        "pid": pid,
        "in_v2train": None,  # filled below
    }
    return entry, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--casf_csv", default=CASF_CSV)
    ap.add_argument("--out", default=os.path.join(
        data_dir("bindnet"), "casf", "lba"))
    args = ap.parse_args()

    df = pd.read_csv(args.casf_csv)
    df["pid"] = df["pid"].astype(str).str.lower()

    entries = []
    meta = []  # (pid, in_v2train) for entries
    fails = {}

    for _, row in df.iterrows():
        pid = row["pid"]
        pK = float(row["pK"])
        in_v2 = int(row.get("in_v2train", 0))
        e, status = build_entry(pid, pK)
        if e is None:
            fails[pid] = status
            print(f"  FAIL {pid}: {status}", flush=True)
        else:
            entries.append(e)
            meta.append((pid, in_v2))

    # Save npy in the format expected by LBADataset
    data = {
        "index": np.arange(len(entries)),
        "num_atoms": np.array([e["num_atoms"] for e in entries], dtype=np.int64),
        "pocket_atoms": np.array([e["pocket_atoms"] for e in entries], dtype=np.int64),
        "ligand_atoms": np.array([e["ligand_atoms"] for e in entries], dtype=np.int64),
        "charges": np.array([e["charges"] for e in entries] + [None], dtype=object)[:-1],
        "positions": np.array([e["positions"] for e in entries] + [None], dtype=object)[:-1],
        "neglog_aff": np.array([e["neglog_aff"] for e in entries], dtype=np.float32),
    }
    # Also save metadata sidecar for later filtering
    meta_arr = np.array(meta, dtype=object)  # (pid, in_v2train)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    npy_path = f"{args.out}_casf.npy"
    meta_path = f"{args.out}_casf_meta.npy"
    np.save(npy_path, data, allow_pickle=True)
    np.save(meta_path, meta_arr, allow_pickle=True)

    print(f"CASF: {len(entries)} entries -> {npy_path}")
    print(f"Meta: {meta_path}")
    if fails:
        print(f"Failures ({len(fails)}): {dict(Counter(fails.values()))}")
        print(f"  failed pids: {list(fails.keys())}")

    # Print summary
    n_leaky = sum(1 for _, iv in meta if iv == 1)
    n_nontrain = sum(1 for _, iv in meta if iv == 0)
    print(f"  leaky (in_v2train=1): {n_leaky}")
    print(f"  nontrain (in_v2train=0): {n_nontrain}")
    print(f"  total: {len(entries)}")


if __name__ == "__main__":
    main()
