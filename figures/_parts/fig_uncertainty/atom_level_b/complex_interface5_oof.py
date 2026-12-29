"""Out-of-fold predictions of the 5 Å complex contact B factor (plain mean over interface protein heavy atoms)
for all 8 models, with the same nested 5x3 ridge, folds and pooled embeddings as panel A.
Writes figures/fig-uncertainty/representation/three-level/complex_interface5_oof_predictions.csv.
Run with cwd = exps/task1/_shared/260923_atom_level_b (token caches)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(R / 'figures'))
from _parts.fig_uncertainty.affinity_density import decode
from _parts.fig_uncertainty.decode_baseline import load_features
from scipy.stats import spearmanr
base = pd.read_csv(R / 'figures/fig-uncertainty/representation/oof-predictions.csv')
iface = pd.read_csv(R / 'figures/fig-uncertainty/affinity/metric-review/ranking-by-metric-filtered-cl3/interface-b-factor-5A.csv')
y = iface.set_index('pid').b_interface5.loc[base.pid].to_numpy()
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
oof = base[['pid', 'fold']].copy(); oof['b_interface5'] = y
for m, x in X.items():
    pred, _, fold, _ = decode(x, y[:, None]); assert np.array_equal(fold, base.fold.to_numpy())
    oof[f'{m}__b_interface5'] = pred[:, 0]; print(m, round(spearmanr(y, pred[:, 0]).statistic, 3))
oof.to_csv(R / 'figures/fig-uncertainty/representation/three-level/complex_interface5_oof_predictions.csv', index=False)
