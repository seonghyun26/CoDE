"""Complex interface B factor: plain mean B of protein heavy atoms within a cutoff of any ligand heavy atom.
Compared with the 1/d^2-weighted contact B factor, same nested ridge / folds / pooled embeddings."""
import sys, numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(R / 'figures'))
from _parts.fig_uncertainty.affinity_density import decode
from _parts.fig_uncertainty.decode_baseline import load_features
from scipy.stats import spearmanr
base = pd.read_csv(R / 'figures/fig-uncertainty/representation/oof-predictions.csv')
atoms = pd.read_pickle('atoms2.pkl'); prot = atoms[atoms.het == 'A']
contact = base.b_contact_invd2.to_numpy(); T = {'contact (1/d², current)': contact}; stats = []
for cut in (4.0, 4.5, 5.0):
    sh = prot[prot.dmin <= cut].groupby('pid').b; mean = sh.mean().reindex(base.pid); n = sh.size().reindex(base.pid).fillna(0)
    T[f'interface ≤{cut:g} Å'] = mean.to_numpy()
    stats.append(dict(cutoff=cut, missing=int(mean.isna().sum()), atoms_median=n.median(), atoms_min=n.min(),
                      rho_vs_contact=spearmanr(contact, mean, nan_policy='omit').statistic))
print(pd.DataFrame(stats).round(3).to_string(index=False))
def pooled(path, key='tokens'):
    P = pd.read_pickle(path)['data']; return np.stack([P[p][key].astype(np.float32).mean(0) for p in base.pid])
def cached(path):
    f = load_features(Path(path)); return np.stack([f[p] for p in base.pid])
X = {'DeepDTA': cached(R / 'exps/task1/DeepDTA/cpu-refit-cl123-seed0-20260921/test-representations.npz'),
     'Nesso-1': cached(R / 'exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921/test-representations.npz'),
     'CheapNet': pooled('cheapnet/cheapnet_atom_tokens.pkl'), 'IPNet': pooled('ipnet/ipnet_atom_tokens.pkl'),
     'ProFSA': cached(R / 'model_zoo/baselines/ProFSA/representation/repr_lp_edrscc_v2_test_seed0.pt'),
     'ESM-2': pooled('esm2/esm2_residue_tokens.pkl'),
     'CoE': cached(R / 'exps/task1/C/representations/atomblob_e49_v5_260723_ar_cvit_100m_v2_mask075_coords.pt'),
     'CoDE': cached(R / 'exps/task1/CDG-v2/representations/atomblob_density_gradmag_e25_v5_260806_cdg_100m_v2_ep100_e25.pt')}
names = list(T); y = np.stack([T[k] for k in names], 1); assert np.isfinite(y).all()
rows = []
for m, x in X.items():
    pred, _, fold, _ = decode(x, y); assert np.array_equal(fold, base.fold.to_numpy())
    rows.append({'model': m, **{k: spearmanr(y[:, j], pred[:, j]).statistic for j, k in enumerate(names)}})
out = pd.DataFrame(rows); out.to_csv('complex_interface_decoding.csv', index=False); print(out.round(3).to_string(index=False))
