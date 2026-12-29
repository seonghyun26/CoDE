"""Atom- and residue-level B decoding from per-token embeddings.

Each pocket atom gets its model's own token: ProFSA = that atom's token, CoE/CoDE = the 2 Å patch
containing it. All models are scored on the SAME atoms (covered by every model), standard amino
acids only. Decoder = MLP(token) -> B, trained on complexes of 4 outer folds, scored on the 5th.

Arms: atom-features-only baseline; token-only per model; token shuffled WITHIN each complex
(keeps the complex-level signal, breaks atom<->token correspondence).
Metrics: pooled Spearman over all atoms; per-complex Spearman (mean, bootstrap CI over complexes).
"""
import json, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
from scipy.stats import spearmanr
torch.set_num_threads(24)
ap = argparse.ArgumentParser(); ap.add_argument('--models', default='CoE,CoDE,ProFSA'); ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--tag', default='main'); ap.add_argument('--exclude', default='')
ap.add_argument('--cover', default='', help='models defining the scored atom set (default: --models)')
ap.add_argument('--no-shuffle', action='store_true', help='skip the within-complex shuffled controls')
a = ap.parse_args()
MODELS = a.models.split(',')

base = pd.read_csv(Path(__file__).resolve().parents[4] / 'figures/fig-uncertainty/representation/oof-predictions.csv')
pids = base.pid.tolist(); FOLD = dict(zip(base.pid, base.fold))
A = pd.read_pickle('atoms2.pkl'); A = A[A.het == 'A'].reset_index(drop=True)
if a.exclude: A = A[~A.pid.isin(set(open(a.exclude).read().split()))].reset_index(drop=True)
A['icode'] = A.icode.str.strip()
A['key'] = list(zip(A.pid, A.chain, A.resnum, A.icode, A.atom))


# ─────────────── token lookup per model: returns (n_atoms, D) float32 with NaN rows = uncovered
VDW = {'C': 1.7, 'N': 1.55, 'O': 1.52, 'S': 1.8}
# Fixed quasi-uniform samples inside the unit ball (Fibonacci shells), shared by every atom.
_g = np.pi * (3 - 5 ** .5); _n = 64
_shell = np.stack([np.cos(_g * np.arange(_n)) * np.sqrt(1 - ((np.arange(_n) + .5) / _n * 2 - 1) ** 2),
                   np.sin(_g * np.arange(_n)) * np.sqrt(1 - ((np.arange(_n) + .5) / _n * 2 - 1) ** 2),
                   (np.arange(_n) + .5) / _n * 2 - 1], 1)
BALL = np.concatenate([_shell * r for r in (.25, .5, .7, .85, .95)] + [np.zeros((1, 3))])   # 321 points
BALL_W = np.concatenate([np.full(_n, r ** 2) for r in (.25, .5, .7, .85, .95)] + [np.ones(1) * .01])  # ~r² shell weight


def patch_tokens(name):
    """CoE/CoDE token at each atom. `name` = CoE|CoDE (patch containing the atom centre),
    CoE-tri|CoDE-tri (trilinear interpolation between the 8 surrounding patch centres),
    CoE-vol|CoDE-vol (mean over patches weighted by how much of the atom's vdW sphere they hold).
    Coverage is always the centre-in-box rule, so all three variants score the same atoms."""
    base_name, mode = (name.split('-') + ['centre'])[:2]
    T = torch.load(f'{base_name}_patch_tokens.pt', weights_only=False)
    out = np.full((len(A), 640), np.nan, np.float32)
    for pid, g in A.groupby('pid').groups.items():
        t = T[pid]; rel = A.loc[g, ['x', 'y', 'z']].to_numpy() - t['center']
        grid = t['patch'].astype(np.float32).reshape(8, 8, 8, -1)
        idx = np.floor((rel + 8) / 2).astype(int); ok = ((idx >= 0) & (idx < 8)).all(1)
        rows = np.asarray(g)[ok]; rel = rel[ok]
        if mode == 'centre':
            i = idx[ok]; out[rows] = grid[i[:, 0], i[:, 1], i[:, 2]]
        elif mode == 'tri':
            u = (rel + 8) / 2 - .5                                   # patch-centre coordinates
            i0 = np.floor(u).astype(int); f = u - i0; acc = 0
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                        j = np.clip(i0 + [dx, dy, dz], 0, 7)         # edge: clamp to the border patch
                        acc = acc + w[:, None] * grid[j[:, 0], j[:, 1], j[:, 2]]
            out[rows] = acc
        else:                                                        # vol
            r = A.loc[rows, 'element'].map(VDW).fillna(1.7).to_numpy()
            pts = rel[:, None, :] + BALL[None] * r[:, None, None]    # (n, 321, 3)
            j = np.floor((pts + 8) / 2).astype(int); inside = ((j >= 0) & (j < 8)).all(-1)
            flat = np.where(inside, j[..., 0] * 64 + j[..., 1] * 8 + j[..., 2], 0)
            w = np.where(inside, BALL_W[None], 0.); w /= w.sum(1, keepdims=True)
            flatgrid = grid.reshape(512, -1)
            out[rows] = np.einsum('np,npd->nd', w, flatgrid[flat])
    return out


def profsa_tokens():
    P = pd.read_pickle('profsa/profsa_atom_tokens.pkl')['data']
    lut = {}
    for pid, d in P.items():
        for i, k in enumerate(zip(d['chain'], d['resnum'], d['icode'], d['atom_name'])):
            lut[(pid, str(k[0]), int(k[1]), str(k[2]).strip(), str(k[3]))] = (pid, i)
    out = np.full((len(A), 512), np.nan, np.float32)
    for r, k in enumerate(A.key):
        hit = lut.get(k)
        if hit: out[r] = P[hit[0]]['tokens'][hit[1]].astype(np.float32)
    return out


GENERIC = {'ESM-2': ('esm2/esm2_residue_tokens.pkl', 'tokens'), 'IPNet': ('ipnet/ipnet_atom_tokens.pkl', 'tokens'),
           'IPNet-prefusion': ('ipnet/ipnet_atom_tokens.pkl', 'tokens_prefusion'), 'CheapNet': ('cheapnet/cheapnet_atom_tokens.pkl', 'tokens')}


def generic_tokens(path, key):
    """Atom-level files (with atom_name) map per atom; residue-level files broadcast to the residue's atoms."""
    P = pd.read_pickle(path)['data']; lut = {}; atom_level = None; D = None
    for pid, d in P.items():
        D = d[key].shape[1]; atom_level = 'atom_name' in d
        cols = [d['chain'], d['resnum'], d['icode']] + ([d['atom_name']] if atom_level else [])
        for i, k in enumerate(zip(*cols)):
            lut[(pid, str(k[0]), int(k[1]), str(k[2]).strip()) + ((str(k[3]),) if atom_level else ())] = (pid, i)
    out = np.full((len(A), D), np.nan, np.float32)
    for r, k in enumerate(A.key):
        hit = lut.get(k if atom_level else k[:4])
        if hit: out[r] = P[hit[0]][key][hit[1]].astype(np.float32)
    return out


def load_tokens(m):
    if m == 'ProFSA': return profsa_tokens()
    if m in GENERIC: return generic_tokens(*GENERIC[m])
    return patch_tokens(m)


COVER = a.cover.split(',') if a.cover else MODELS
TOK = {m: load_tokens(m) for m in dict.fromkeys(MODELS + COVER)}
cover = np.all([~np.isnan(TOK[m][:, 0]) for m in COVER], 0)
TOK = {m: TOK[m] for m in MODELS}
for m in MODELS: print(m, 'covers', (~np.isnan(TOK[m][:, 0])).mean().round(3), 'of protein pocket atoms')
A = A[cover].reset_index(drop=True); TOK = {m: t[cover] for m, t in TOK.items()}
keep = A.groupby('pid').pid.transform('size') >= 10          # need atoms to rank within a complex
A = A[keep].reset_index(drop=True); TOK = {m: t[keep.to_numpy()] for m, t in TOK.items()}
print('common atoms', len(A), 'complexes', A.pid.nunique(), 'median atoms/complex', A.groupby('pid').size().median())

RES = sorted(A.resname.unique()); ELEM = ['C', 'N', 'O', 'S']


def atom_feats(df):
    f = [df.dmin.clip(upper=15) / 10, np.log(df.w_invd2), df.atom.isin(['N', 'CA', 'C', 'O']).astype(float)]
    f += [(df.element == e).astype(float) for e in ELEM] + [(df.resname == r).astype(float) for r in RES]
    return np.stack(f, 1).astype(np.float32)


# ─────────────── residue-level table: mean over the common atoms of each residue
def residue_level():
    g = A.groupby(['pid', 'chain', 'resnum', 'icode'], sort=False)
    R = g.agg(b=('b', 'mean'), dmin=('dmin', 'min'), w=('w_invd2', 'sum'), resname=('resname', 'first'), n=('b', 'size')).reset_index()
    gid = g.ngroup().to_numpy()
    tok = {m: np.stack([np.bincount(gid, weights=t[:, j], minlength=len(R)) for j in range(t.shape[1])], 1) / R.n.to_numpy()[:, None]
           for m, t in TOK.items()}
    feats = np.concatenate([np.stack([R.dmin.clip(upper=15) / 10, np.log(R.w)], 1),
                            np.stack([(R.resname == r).astype(float) for r in RES], 1)], 1).astype(np.float32)
    return R, {k: v.astype(np.float32) for k, v in tok.items()}, feats


def mlp(d):
    return nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 1))


def cv_predict(X, y, cid_pid, seeds):
    fold = np.array([FOLD[p] for p in cid_pid]); pred = np.zeros(len(y))
    for f in range(5):
        tr_all, te = np.where(fold != f)[0], np.where(fold == f)[0]
        cpx = np.array(sorted(set(cid_pid[tr_all])))
        for s in range(seeds):
            rng = np.random.default_rng(100 * f + s); val_c = set(rng.choice(cpx, len(cpx) // 5, replace=False))
            isval = np.array([p in val_c for p in cid_pid[tr_all]]); tr, va = tr_all[~isval], tr_all[isval]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; ym, ys = y[tr].mean(), y[tr].std()
            Xt = torch.tensor((X - mu) / sd, dtype=torch.float32); Yt = torch.tensor((y - ym) / ys, dtype=torch.float32)
            torch.manual_seed(s); net = mlp(X.shape[1]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
            best, state, wait = np.inf, None, 0
            for ep in range(80):
                net.train(); order = tr[np.random.permutation(len(tr))]
                for i in range(0, len(tr), 2048):
                    ix = torch.tensor(order[i:i+2048])
                    opt.zero_grad(); ((net(Xt[ix]).squeeze(1) - Yt[ix]) ** 2).mean().backward(); opt.step()
                net.eval()
                with torch.no_grad(): v = ((net(Xt[va]).squeeze(1) - Yt[va]) ** 2).mean().item()
                if v < best - 1e-5: best, state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait > 8: break
            net.load_state_dict(state); net.eval()
            with torch.no_grad(): pred[te] += net(Xt[te]).squeeze(1).numpy() / seeds
    return pred


def within(pidv, y, p):
    out = {}
    for c in np.unique(pidv):
        m = pidv == c
        if m.sum() >= 5 and np.ptp(y[m]) > 0 and np.ptp(p[m]) > 0: out[c] = spearmanr(y[m], p[m]).statistic
    return pd.Series(out)


def shuffle_within(X, pidv, seed=0):
    rng = np.random.default_rng(seed); X = X.copy()
    for c in np.unique(pidv):
        ix = np.where(pidv == c)[0]; X[ix] = X[rng.permutation(ix)]
    return X


def run(level, pidv, y_raw, feats, tok):
    z = pd.Series(y_raw).groupby(pidv).transform(lambda s: (s - s.mean()) / (s.std() + 1e-6)).to_numpy()
    arms = [('atom-features', feats)] + [(m, tok[m]) for m in MODELS]
    if not a.no_shuffle: arms += [(f'{m} (shuffled within complex)', shuffle_within(tok[m], pidv)) for m in MODELS]
    rows, per = [], {}
    for tname, y in [('B', y_raw), ('within-complex z B', z)]:
        for name, X in arms:
            p = cv_predict(X, y, pidv, a.seeds); w = within(pidv, y, p); per[(tname, name)] = w
            rows.append(dict(level=level, target=tname, arm=name, n=len(y), n_complex=len(w),
                             pooled_rho=spearmanr(y, p).statistic, within_rho_mean=w.mean(), within_rho_median=w.median()))
            print(rows[-1], flush=True)
    # bootstrap CI (over complexes) for within-complex mean rho, and paired differences
    rng = np.random.default_rng(0); B = 2000
    for r in rows:
        w = per[(r['target'], r['arm'])]; cs = w.index.to_numpy()
        bs = [w.loc[rng.choice(cs, len(cs))].mean() for _ in range(B)]; r['within_lo'], r['within_hi'] = np.percentile(bs, [2.5, 97.5])
    diffs = []
    for tname in ['B', 'within-complex z B']:
        for m1 in MODELS + ['atom-features']:
            for m2 in MODELS:
                if m1 == m2: continue
                d = (per[(tname, m2)] - per[(tname, m1)]).dropna(); cs = d.index.to_numpy()
                bs = [d.loc[rng.choice(cs, len(cs))].mean() for _ in range(B)]
                diffs.append(dict(level=level, target=tname, contrast=f'{m2} - {m1}', diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    return rows, diffs, per


rows, diffs, per_all = [], [], {}
r, d, p = run('atom', A.pid.to_numpy(), A.b.to_numpy(float), atom_feats(A), TOK); rows += r; diffs += d
for k, v in p.items(): per_all[('atom',) + k] = v
R, rtok, rfeat = residue_level()
r, d, p = run('residue', R.pid.to_numpy(), R.b.to_numpy(float), rfeat, rtok); rows += r; diffs += d
for k, v in p.items(): per_all[('residue',) + k] = v
pd.DataFrame(rows).to_csv(f'atomtok_{a.tag}_scores.csv', index=False); pd.DataFrame(diffs).to_csv(f'atomtok_{a.tag}_contrasts.csv', index=False)
pd.concat({'|'.join(k): v for k, v in per_all.items()}, names=['arm', 'pid']).rename('rho').reset_index().to_csv(f'atomtok_{a.tag}_per_complex.csv', index=False)
json.dump(dict(models=MODELS, n_atoms=len(A), n_residues=len(R), n_complex=int(A.pid.nunique()), seeds=a.seeds), open(f'atomtok_{a.tag}_meta.json', 'w'), indent=1)
