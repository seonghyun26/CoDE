"""
Robust ligand parse: use the repo's parse_sdf_file (TargetDiff pipeline, exactly
as IPNet was featurized). If strict RDKit SanitizeMol fails (valence exceptions on
some PDBbind ligands), fall back to a PARTIAL sanitize that skips the valence check
but still yields element / aromatic / hybridization + the ATOM_FAMILIES feature
factory -- so the add_aromatic index for recovered ligands is computed identically.

This only affects ligands that would otherwise be DROPPED; it never changes the
featurization of ligands that already parse under the strict path.
"""
import os
import sys
import numpy as np
from rdkit import Chem
from rdkit.Chem import ChemicalFeatures
from rdkit import RDConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data import parse_sdf_file, ATOM_FAMILIES, ATOM_FAMILIES_ID, BOND_TYPES


def _partial_sanitize(rdmol):
    # sanitize everything except strict valence properties, so aromaticity /
    # hybridization perception still runs.
    flags = (Chem.SanitizeFlags.SANITIZE_ALL
             ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    Chem.SanitizeMol(rdmol, sanitizeOps=flags, catchErrors=True)
    return rdmol


def _parse_partial(path):
    if path.endswith('.sdf'):
        rdmol = Chem.MolFromMolFile(path, sanitize=False)
    elif path.endswith('.mol2'):
        rdmol = Chem.MolFromMol2File(path, sanitize=False)
    else:
        raise ValueError(path)
    if rdmol is None:
        raise RuntimeError('MolFromFile returned None')
    _partial_sanitize(rdmol)
    try:
        rdmol = Chem.RemoveHs(rdmol, sanitize=False)
    except Exception:  # noqa
        pass

    fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdefName)
    rd_num_atoms = rdmol.GetNumAtoms()
    feat_mat = np.zeros([rd_num_atoms, len(ATOM_FAMILIES)], dtype=np.compat.long)
    try:
        for feat in factory.GetFeaturesForMol(rdmol):
            feat_mat[feat.GetAtomIds(), ATOM_FAMILIES_ID[feat.GetFamily()]] = 1
    except Exception:  # noqa
        pass  # aromatic bit may be missing for a few atoms; falls back to non-aromatic

    hybridization = []
    for atom in rdmol.GetAtoms():
        hybridization.append((atom.GetIdx(), str(atom.GetHybridization())))
    hybridization = [v[1] for v in sorted(hybridization)]

    pos = np.array(rdmol.GetConformers()[0].GetPositions(), dtype=np.float32)
    element = np.array([rdmol.GetAtomWithIdx(i).GetAtomicNum()
                        for i in range(rd_num_atoms)], dtype=np.int)

    row, col, edge_type = [], [], []
    for bond in rdmol.GetBonds():
        s, e = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        row += [s, e]; col += [e, s]
        edge_type += 2 * [BOND_TYPES.get(bond.GetBondType(), 0)]
    edge_index = np.array([row, col], dtype=np.long) if row else np.zeros((2, 0), dtype=np.long)
    edge_type = np.array(edge_type, dtype=np.long)
    if edge_index.shape[1] > 0:
        perm = (edge_index[0] * rd_num_atoms + edge_index[1]).argsort()
        edge_index = edge_index[:, perm]; edge_type = edge_type[perm]

    return {
        'smiles': Chem.MolToSmiles(rdmol),
        'element': element,
        'pos': pos,
        'bond_index': edge_index,
        'bond_type': edge_type,
        'center_of_mass': pos.mean(0),
        'atom_feature': feat_mat,
        'hybridization': hybridization,
    }


def parse_ligand_robust(sdf, mol2):
    """Strict first (both files), then partial (both files). Returns (dict, mode)."""
    errs = []
    # strict path = exactly the repo's parse_sdf_file
    for cand in [sdf, mol2]:
        if cand and os.path.exists(cand):
            try:
                return parse_sdf_file(cand), 'strict'
            except Exception as e:  # noqa
                errs.append(f'strict:{os.path.basename(cand)}:{str(e)[:60]}')
    # partial fallback
    for cand in [sdf, mol2]:
        if cand and os.path.exists(cand):
            try:
                return _parse_partial(cand), 'partial'
            except Exception as e:  # noqa
                errs.append(f'partial:{os.path.basename(cand)}:{str(e)[:60]}')
    raise RuntimeError('; '.join(errs))
