"""Generated ligands, reference ligands and pockets, laid out the way the evaluation reads them.

A run directory holds one folder per CrossDocked test pocket:

    <run_dir>/target_NN/
        samples.sdf             one record per generated ligand; a record RDKit cannot sanitise,
                                or one with disconnected fragments, counts as invalid
        <ligand>.sdf            the crystal reference ligand
        <ligand>_pocket10.pdb   the 10 Å pocket crop the generator was conditioned on

NN is the pocket's index in dataset/data/data_test.pt, TargetDiff's test split. Baselines released
in TargetDiff's meta format are written into this layout by `stage_meta`.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[2]
TEST_SET = REPO / "dataset/data/crossdocked/test_set"
TEST_POCKETS = REPO / "dataset/data/crossdocked/test_pockets"
TARGET_LISTS = {"p79": Path(__file__).with_name("targets_p79.txt")}


def target_names(targets: Optional[str]) -> Optional[List[str]]:
    """A target list by name ("p79") or file; None or "all" means every target."""
    if targets in (None, "all"):
        return None
    path = TARGET_LISTS.get(targets, Path(targets))
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def target_dirs(run_dir, targets: Optional[str] = None) -> List[Path]:
    """The run's target_NN folders, restricted to a target list when one is given."""
    dirs = sorted(p for p in Path(run_dir).glob("target_*") if p.is_dir())
    keep = target_names(targets)
    if keep is None:
        return dirs
    require_targets(keep, {d.name for d in dirs})
    return [d for d in dirs if d.name in keep]


def require_targets(requested, available):
    missing = set(requested) - available
    if missing:
        raise SystemExit(f"Missing {len(missing)} requested targets: {', '.join(sorted(missing))}")


def pocket_pdb(target_dir) -> Optional[Path]:
    return next(iter(sorted(Path(target_dir).glob("*_pocket10.pdb"))), None)


def reference_sdf(target_dir) -> Optional[Path]:
    return next((p for p in sorted(Path(target_dir).glob("*.sdf")) if p.name != "samples.sdf"), None)


def load_reference(target_dir) -> Optional[Chem.Mol]:
    """The crystal reference ligand (TargetDiff keeps one per pocket)."""
    path = reference_sdf(target_dir)
    if path is None:
        return None
    mols = [m for m in Chem.SDMolSupplier(str(path), sanitize=True) if m is not None]
    return mols[0] if mols else None


def full_receptor(target_dir, test_set=TEST_SET) -> Optional[Path]:
    """The whole receptor a target's pocket crop was cut from, or None.

    Crops are named <pocket folder>__<ligand>_pocket10.pdb in our runs and <ligand>_pocket10.pdb in
    TargetDiff's evaluation tree; the receptor is <pocket folder>/<ligand[:10]>.pdb, i.e.
    <PDB id>_<chain>_rec.pdb. None rather than a fallback to the crop, since a run that mixed the
    two receptors could not be read.
    """
    crop = pocket_pdb(target_dir)
    if crop is None:
        return None
    base = crop.name[:-len("_pocket10.pdb")]
    ligand = base.split("__", 1)[1] if "__" in base else base
    name = ligand[:10] + ".pdb"
    if "__" in base:
        path = test_set / base.split("__", 1)[0] / name
        if path.exists():
            return path
    hits = sorted(test_set.glob("*/" + name))
    return hits[0] if len(hits) == 1 else None


def load_samples(target_dir) -> Tuple[int, List[Tuple[int, Chem.Mol]]]:
    """(number of records, [(record index, ligand)] for the valid ones)."""
    n, valid = 0, []
    sdf = Path(target_dir) / "samples.sdf"
    if not sdf.exists():
        return 0, []
    for i, mol in enumerate(Chem.SDMolSupplier(str(sdf), sanitize=True)):
        n += 1
        if mol is None:
            continue
        try:
            smiles = Chem.MolToSmiles(mol)
        except Exception:
            continue
        if "." not in smiles:
            valid.append((i, mol))
    return n, valid


def parse_pocket(pdb_path) -> Tuple[np.ndarray, List[str]]:
    """Heavy-atom coordinates and elements of a pocket PDB."""
    coords, elements = [], []
    for line in open(pdb_path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            continue
        element = line[76:78].strip() if len(line) > 76 else ""
        if not element:
            element = "".join(c for c in line[12:16] if c.isalpha())[:2].capitalize()
        if element not in ("H", "D"):
            coords.append(xyz)
            elements.append(element)
    return np.array(coords, dtype=float), elements


def stage_meta(bundles: Sequence[str], out_dir, template=TEST_POCKETS, targets: Optional[str] = None,
               force: bool = False) -> Tuple[int, int]:
    """Write TargetDiff-format meta bundles into target_NN folders; returns (pockets, molecules).

    A bundle is a .pt list with one entry list per test pocket ({mol, ligand_filename, ...});
    several bundles (main, second half, re-run fill) are concatenated pocket by pocket. The pocket
    crop and reference ligand are copied from `template`. Entry i is checked against target_i's
    reference ligand name, and a mismatch aborts: molecules scored against the wrong pocket give
    numbers that look entirely reasonable.
    """
    from filecmp import cmp
    import shutil
    from tempfile import TemporaryDirectory

    import torch

    merged: List[list] = [[] for _ in range(100)]
    for bundle in bundles:
        for i, entries in enumerate(torch.load(bundle, weights_only=False)):
            merged[i].extend(entries)
    keep = target_names(targets)
    available = {f"target_{i:02d}" for i, rows in enumerate(merged) if rows}
    if keep is not None:
        require_targets(keep, available)
    else:
        require_targets([d.name for d in target_dirs(out_dir)], available)
    pockets = molecules = 0
    for i, entries in enumerate(merged):
        target = "target_{:02d}".format(i)
        if not entries or (keep is not None and target not in keep):
            continue
        src = Path(template) / target
        ref = reference_sdf(src)
        names = {entry["ligand_filename"].replace("/", "__") for entry in entries}
        if ref is None or names != {ref.name}:
            raise SystemExit(f"{target}: bundle references {sorted(names)} do not match template {ref}")
        dst = Path(out_dir) / target
        dst.mkdir(parents=True, exist_ok=True)
        templates = (ref, pocket_pdb(src))
        for old, new in zip((reference_sdf(dst), pocket_pdb(dst)), templates):
            if old is not None and (new is None or new.name != old.name):
                raise ValueError(f"{target}: conflicting template file {old}")
        sdf = dst / "samples.sdf"
        mols = [entry["mol"] for entry in entries if entry.get("mol") is not None]
        if not mols:
            raise ValueError(f"{target}: no molecules to write")
        with TemporaryDirectory(dir=dst) as tmp:
            pending = Path(tmp) / sdf.name
            with Chem.SDWriter(str(pending)) as writer:
                for mol in mols:
                    writer.write(mol)
            for src_file in templates:
                if src_file is not None:
                    dest = dst / src_file.name
                    if not dest.exists() or not cmp(src_file, dest, shallow=False):
                        shutil.copy2(src_file, Path(tmp) / src_file.name).replace(dest)
            if not force and sdf.exists() and cmp(pending, sdf, shallow=False):
                continue
            pending.replace(sdf)
        pockets += 1
        molecules += len(mols)
    return pockets, molecules
