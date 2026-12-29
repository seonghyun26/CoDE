"""
Featurize a (pocket.pdb, ligand.sdf/.mol2) complex EXACTLY as IPNet's BAPNet was
pretrained, reusing the ipdiff repo's own parsers + featurizers.

BAPNet.extract_features(lig_coords, pocket_coords, lig_a_hidx, pocket_a_hidx,
                        pocket_r_hidx, lig_mask, pocket_mask)
index conventions (verified from models/molopt_score_model.py:484-488):
  lig_a_hidx    = ligand_v          (FeaturizeLigandAtom add_aromatic index)
  pocket_a_hidx = argmax(protein_v[:, :6])   (elem one-hot H,C,N,O,S,Se)
  pocket_r_hidx = argmax(protein_v[:, 6:26])  (residue one-hot, 20 AAs)

We build protein_v via FeaturizeProteinAtom and ligand_v via
FeaturizeLigandAtom(mode='add_aromatic') on ProteinLigandData, so the exact same
vocab / one-hot ordering is used. No hand-rolled vocab.
"""
import os
import torch

from utils.data import PDBProtein
from datasets.pl_data import ProteinLigandData, torchify_dict
from utils.transforms import FeaturizeProteinAtom, FeaturizeLigandAtom
from _edrscc.parse_robust import parse_ligand_robust
from _edrscc.common import STRUCT_BASES  # noqa: E402

_protein_feat = FeaturizeProteinAtom()
_ligand_feat = FeaturizeLigandAtom(mode='add_aromatic')


def _ligand_path(pid_dir, pid):
    sdf = os.path.join(pid_dir, f'{pid}_ligand.sdf')
    mol2 = os.path.join(pid_dir, f'{pid}_ligand.mol2')
    if os.path.exists(sdf):
        return sdf, mol2 if os.path.exists(mol2) else None
    if os.path.exists(mol2):
        return None, mol2
    raise FileNotFoundError(f'no ligand file for {pid} in {pid_dir}')


def build_data(pid, structures_root, strip_h=True):
    """Return the BAPNet featurization tensors for one complex.

    strip_h: drop hydrogens (element index 0) from ligand & pocket to match how
    IPNet was pretrained (TargetDiff heavy-atom ligands + heavy-atom pocket10).

    Tries ligand .sdf first, falls back to .mol2 (both for parse and if sdf fails).
    """
    pid_dir = os.path.join(structures_root, pid)
    pocket_pdb = os.path.join(pid_dir, f'{pid}_pocket.pdb')
    if not os.path.exists(pocket_pdb):
        raise FileNotFoundError(f'no pocket pdb: {pocket_pdb}')

    sdf, mol2 = _ligand_path(pid_dir, pid)

    # ligand parse — strict repo parser first (sdf, mol2), partial-sanitize fallback
    # (recovers PDBbind ligands with valence exceptions; same add_aromatic vocab).
    try:
        ligand_dict, _parse_mode = parse_ligand_robust(sdf, mol2)
    except Exception as e:  # noqa
        raise RuntimeError(f'ligand parse failed for {pid}: {e}')

    pocket_dict = PDBProtein(pocket_pdb).to_dict_atom()

    data = ProteinLigandData.from_protein_ligand_dicts(
        protein_dict=torchify_dict(pocket_dict),
        ligand_dict=torchify_dict(ligand_dict),
    )
    # protein_v  = [6 elem, 20 aa, 1 backbone]  (27-d)
    data = _protein_feat(data)
    # ligand_v (add_aromatic index) -> data.ligand_atom_feature_full
    data = _ligand_feat(data)

    protein_v = data.protein_atom_feature.float()          # (Np, 27)
    ligand_v = data.ligand_atom_feature_full.long()        # (Nl,)

    lig_a_hidx = ligand_v                                   # (Nl,)
    pocket_a_hidx = torch.argmax(protein_v[:, :6], dim=1)   # (Np,)
    pocket_r_hidx = torch.argmax(protein_v[:, 6:26], dim=1) # (Np,)

    lig_coords = data.ligand_pos.float()                   # (Nl, 3)
    pocket_coords = data.protein_pos.float()               # (Np, 3)

    # --- strip hydrogens to match IPNet's TargetDiff training distribution ---
    # IPNet was pretrained on TargetDiff CrossDocked data: ligands via RDKit
    # RemoveHs (heavy-atom) and pocket10 PDBs are heavy-atom only. Our PDBbind
    # structures carry explicit H in both pocket.pdb and some robust-parsed
    # ligands; feeding H (element index 0 in BOTH vocabs) is out-of-distribution
    # for the frozen embeddings and severely degrades the reprs. Drop index==0.
    if strip_h:
        lmask = lig_a_hidx != 0
        pmask = pocket_a_hidx != 0
        lig_coords = lig_coords[lmask]
        lig_a_hidx = lig_a_hidx[lmask]
        pocket_coords = pocket_coords[pmask]
        pocket_a_hidx = pocket_a_hidx[pmask]
        pocket_r_hidx = pocket_r_hidx[pmask]

    return {
        'pid': pid,
        'lig_coords': lig_coords,
        'pocket_coords': pocket_coords,
        'lig_a_hidx': lig_a_hidx,
        'pocket_a_hidx': pocket_a_hidx,
        'pocket_r_hidx': pocket_r_hidx,
        'n_lig': lig_coords.shape[0],
        'n_poc': pocket_coords.shape[0],
    }


if __name__ == '__main__':
    import sys
    root = STRUCT_BASES[0]   # dataset/data/pdbbind/structures/pbpp-2020
    pid = sys.argv[1] if len(sys.argv) > 1 else '10gs'
    d = build_data(pid, root)
    print(f'pid={pid}')
    print(f"  n_lig={d['n_lig']} n_poc={d['n_poc']}")
    print(f"  lig_a_hidx (min,max)=({int(d['lig_a_hidx'].min())},{int(d['lig_a_hidx'].max())}) "
          f"uniq={sorted(set(d['lig_a_hidx'].tolist()))}")
    print(f"  pocket_a_hidx (min,max)=({int(d['pocket_a_hidx'].min())},{int(d['pocket_a_hidx'].max())}) "
          f"uniq={sorted(set(d['pocket_a_hidx'].tolist()))}")
    print(f"  pocket_r_hidx (min,max)=({int(d['pocket_r_hidx'].min())},{int(d['pocket_r_hidx'].max())})")
