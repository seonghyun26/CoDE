"""Complex contact B factor (5 Å interface mean) decoded with an MLP from each model's pooled embedding.
Same 732 complexes and 5 outer folds as the ridge version; inner 20% of training complexes for early stopping;
3 seeds, predictions averaged. Writes figures/fig-uncertainty/representation/three-level/complex_interface5_mlp_oof_predictions.csv.
Run with cwd = exps/task1/_shared/260923_atom_level_b (token caches)."""
import sys, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(R / 'figures'))
from _parts.fig_uncertainty.decode_baseline import load_features
from scipy.stats import spearmanr
torch.set_num_threads(16)
base = pd.read_csv(R / 'figures/fig-uncertainty/representation/oof-predictions.csv'); fold = base.fold.to_numpy()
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
SEEDS = 3
def mlp(d):
    return nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 1))
oof = base[['pid', 'fold']].copy(); oof['b_interface5'] = y
for m, x in X.items():
    pred = np.zeros(len(y))
    for f in range(5):
        tr_all, te = np.where(fold != f)[0], np.where(fold == f)[0]
        for s in range(SEEDS):
            rng = np.random.default_rng(100 * f + s); perm = rng.permutation(tr_all); k = len(perm) // 5
            tr, va = perm[k:], perm[:k]
            mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6; ym, ys = y[tr].mean(), y[tr].std()
            Xt = torch.tensor((x - mu) / sd, dtype=torch.float32); Yt = torch.tensor((y - ym) / ys, dtype=torch.float32)
            torch.manual_seed(s); net = mlp(x.shape[1]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
            best, state, wait = np.inf, None, 0
            for ep in range(300):
                net.train(); order = tr[np.random.default_rng(1000 * s + ep).permutation(len(tr))]
                for i in range(0, len(order), 64):
                    ix = torch.tensor(order[i:i + 64]); opt.zero_grad(); ((net(Xt[ix]).squeeze(1) - Yt[ix]) ** 2).mean().backward(); opt.step()
                net.eval()
                with torch.no_grad(): v = ((net(Xt[va]).squeeze(1) - Yt[va]) ** 2).mean().item()
                if v < best - 1e-5: best, state, wait = v, {k_: t.clone() for k_, t in net.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait > 30: break
            net.load_state_dict(state); net.eval()
            with torch.no_grad(): pred[te] += (net(Xt[te]).squeeze(1).numpy() * ys + ym) / SEEDS
    oof[f'{m}__b_interface5'] = pred; print(m, round(spearmanr(y, pred).statistic, 3), flush=True)
oof.to_csv(R / 'figures/fig-uncertainty/representation/three-level/complex_interface5_mlp_oof_predictions.csv', index=False)
