"""Complex contact B factor (interface definition): plain mean B of protein heavy atoms (ATOM records)
within 5 Å of any ligand heavy atom, read from the PDBbind pocket file. One row per complex of the
733-complex filtered CL3 affinity cohort.

b_interface5_z normalizes it exactly as b_contact_invd2_z was normalized (the retired eval_affinity_uncertainty.py):
(value − whole-protein mean B from bfactors.json) / sample SD of the protein file's heavy-atom B. The same mean/SD are
checked to reproduce the stored b_contact_invd2_z of every complex."""
import sys, json, hashlib, numpy as np, pandas as pd, gemmi
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(R / 'figures/_parts/fig_uncertainty'))
import uncertainty_descriptors as ud
CUT = 5.0
# Whole-protein B mean/SD per complex (the retired eval_affinity_uncertainty.BFACTORS).
BFAC = json.loads((R / 'dataset/data/pdbbind/bfactors.json').read_text())
DATA = R / 'figures/fig-uncertainty/affinity/metric-review/ranking-by-metric-filtered-cl3'
S = R / 'dataset/data/pdbbind/structures/pbpp-2020'
# The frozen 733-case table, not DATA/per-complex.csv: update_filtered.prepare() rebuilds that one from this output.
src = R / 'figures/fig-uncertainty/affinity/cl3-5seed/per-complex.csv'; base = pd.read_csv(src).set_index('pid')
rows = []
for pid in base.index:
    st = gemmi.read_structure(str(S / pid / f'{pid}_pocket.pdb')); st.remove_hydrogens()
    lig = ud.ligand_coords(S / pid / f'{pid}_ligand.sdf')
    b = [a.b_iso for ch in st[0] for r in ch if r.het_flag == 'A' for a in r
         if np.sqrt(((lig - [a.pos.x, a.pos.y, a.pos.z]) ** 2).sum(1)).min() <= CUT]
    pocket_b = np.asarray([a[3] for a in ud.protein_atoms(S / pid / f'{pid}_pocket.pdb')])
    mu = (BFAC.get(pid) or {}).get('mean_protein_b')
    mu = float(pocket_b.mean()) if mu is None or mu != mu else float(mu)
    protein = S / pid / f'{pid}_protein.pdb'
    protein_b = np.asarray([a[3] for a in ud.protein_atoms(protein)]) if protein.exists() else pocket_b
    sd = float(protein_b.std(ddof=1))
    assert np.isclose((base.b_contact_invd2[pid] - mu) / sd, base.b_contact_invd2_z[pid], rtol=1e-9, atol=1e-12), pid
    rows.append(dict(pid=pid, b_interface5=float(np.mean(b)), n_interface_atoms=len(b),
                     b_interface5_z=float((np.mean(b) - mu) / sd), protein_mean_b=mu, protein_b_sd=sd))
out = pd.DataFrame(rows); assert out.n_interface_atoms.min() > 0
path = DATA / 'interface-b-factor-5A.csv'; out.to_csv(path, index=False)
(DATA / 'interface-b-factor-5A-provenance.json').write_text(json.dumps(dict(
    definition=f'mean isotropic B of protein heavy atoms (ATOM records, pocket file) within {CUT:g} Å of any ligand heavy atom',
    definition_z='(b_interface5 - protein_mean_b) / protein_b_sd; same normalization as b_contact_invd2_z, verified per complex',
    source=str(src), source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), n=len(out),
    sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2) + '\n')
print(out.describe().round(2).to_string())
