"""Extract per-atom pocket embeddings from the public pretrained IPNet (IPDiff, ICLR 2024).

Frozen forward = BAPNet.extract_features (exactly what IPDiff feeds its diffusion model):
the 128-d output of the final GATConv fusion layer, per node, before any pooling/readout.

Featurization follows the TargetDiff pipeline used by IPDiff:
  pocket : utils.data.PDBProtein semantics (ATOM records only, element from cols 77-78,
           residue center-of-mass incl. all atoms) + FeaturizeProteinAtom
           -> a_hidx = argmax(one-hot element over [H,C,N,O,S,Se]), r_hidx = AA index (20 std)
  crop   : 'pocket10' = extract_pockets.py rule (residue CoM < 10 A of any heavy ligand atom)
           'full'     = every ATOM residue of the PDBbind {pid}_pocket.pdb
  ligand : utils.data.parse_sdf_file (sanitize, RemoveHs, BaseFeatures 'Aromatic' family)
           + FeaturizeLigandAtom('add_aromatic')
Repo files are imported read-only; nothing in src/ is modified.
Run with cwd = exps/task1/_shared/260923_atom_level_b: ipnet/src/ there is the IPDiff checkout.
"""
import argparse, os, sys, time, json
import numpy as np
import pandas as pd
import torch
import types

# numpy>=2 runtime shim for aliases used by TargetDiff's utils/data.py (np.compat.long, np.int, np.long)
if not hasattr(np, 'compat'):
    np.compat = types.SimpleNamespace(long=np.int64)
for _n in ('int', 'long'):
    if not hasattr(np, _n):
        setattr(np, _n, np.int64)

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
SRC = os.path.join(os.path.abspath('ipnet'), 'src')
sys.path.insert(0, SRC)
from graphbap.bapnet import BAPNet  # noqa: E402
from utils.data import PDBProtein, parse_sdf_file  # noqa: E402
from utils.transforms import get_index, AROMATIC_FEAT_MAP_IDX  # noqa: E402
import gemmi  # noqa: E402
from rdkit import RDLogger  # noqa: E402
RDLogger.DisableLog('rdApp.*')

STRUCT = os.path.join(REPO, 'dataset', 'data', 'pdbbind', 'structures', 'pbpp-2020')
PID_CSV = os.path.join(REPO, 'figures', 'fig-uncertainty', 'representation', 'oof-predictions.csv')
CKPT = os.path.join(SRC, 'pretrained_models', 'ipnet')
PROT_Z = [1, 6, 7, 8, 16, 34]  # FeaturizeProteinAtom.atomic_numbers


def load_model():
    net = BAPNet(ckpt_path=CKPT, hidden_nf=128)  # prints 1 missing key (FusionGraph.0.lin.weight)
    sd = torch.load(CKPT, map_location='cpu', weights_only=False)['state_dict']
    # PyG 2.0.4 GATConv(int in_channels) stored a SHARED lin_src==lin_dst; PyG>=2.3 names it `lin`.
    ws, wd = sd.pop('FusionGraph.0.lin_src.weight'), sd.pop('FusionGraph.0.lin_dst.weight')
    assert torch.equal(ws, wd)
    sd['FusionGraph.0.lin.weight'] = ws
    net.load_state_dict(sd, strict=True)
    net.freeze_the_model()
    return net


def ligand_inputs(pid):
    d = os.path.join(STRUCT, pid)
    errs = []
    for fn in (f'{pid}_ligand.sdf', f'{pid}_ligand.mol2'):
        try:
            lig = parse_sdf_file(os.path.join(d, fn))
            arom = [v[AROMATIC_FEAT_MAP_IDX] for v in lig['atom_feature']]
            v = [get_index(e, h, a, 'add_aromatic') for e, h, a in zip(lig['element'], lig['hybridization'], arom)]
            return lig['pos'].astype(np.float32), np.array(v, dtype=np.int64), lig['element'], fn
        except Exception as e:  # noqa: BLE001
            errs.append(f'{fn}: {type(e).__name__}: {e}')
    raise RuntimeError(' | '.join(errs))


def pocket_atoms(pid, lig_pos_heavy, crop, keep_h):
    """Returns per-atom arrays for model input + identity keys taken from gemmi on the SAME file."""
    path = os.path.join(STRUCT, pid, f'{pid}_pocket.pdb')
    # PDBProtein raises KeyError on non-standard residue names in ATOM records (TargetDiff would drop
    # the whole complex). We reproduce its per-line parsing but drop only the offending residues.
    st = gemmi.read_structure(path)
    st.setup_entities()
    model = st[0]
    recs = []  # one per ATOM line, in file order
    for ch in model:
        for res in ch:
            if res.het_flag != 'A':
                continue
            for at in res:
                recs.append((ch.name, res.seqid.num, res.seqid.icode.strip(), res.name, at.name,
                             at.altloc if at.altloc != '\0' else '', at.element.atomic_number,
                             at.element.weight, (at.pos.x, at.pos.y, at.pos.z)))
    df = pd.DataFrame(recs, columns=['chain', 'resnum', 'icode', 'resname', 'atom_name', 'altloc', 'Z', 'w', 'pos'])
    n_heavy_all = int((df.Z > 1).sum())
    std = df.resname.isin(PDBProtein.AA_NAME_NUMBER.keys())
    n_nonstd_heavy = int(((~std) & (df.Z > 1)).sum())
    df = df[std].reset_index(drop=True)
    pos = np.stack(df.pos.values).astype(np.float32)
    rkey = df.chain + '|' + df.resnum.astype(str) + '|' + df.icode
    if crop == 'pocket10':
        keep_res = set()
        for k, g in df.groupby(rkey, sort=False):
            com = (pos[g.index] * g.w.values[:, None]).sum(0) / g.w.values.sum()
            if np.min(np.linalg.norm(lig_pos_heavy - com[None], axis=1)) < 10.0:
                keep_res.add(k)
        m = rkey.isin(keep_res).values
    else:
        m = np.ones(len(df), bool)
    if not keep_h:
        m &= (df.Z > 1).values
    df, pos = df[m].reset_index(drop=True), pos[m]
    zoh = df.Z.values[:, None] == np.array(PROT_Z)[None]
    a_hidx = zoh.argmax(1)  # == torch.argmax(one_hot) in molopt_score_model (non-listed Z -> 0 = 'H')
    n_unlisted_elem = int((~zoh.any(1)).sum())
    r_hidx = df.resname.map(PDBProtein.AA_NAME_NUMBER).values.astype(np.int64)
    return df, pos, a_hidx.astype(np.int64), r_hidx, dict(n_heavy_all=n_heavy_all, n_nonstd_heavy=n_nonstd_heavy,
                                                           n_unlisted_elem=n_unlisted_elem)


@torch.no_grad()
def head_readouts(net, O_C, n_lig):
    out = {}
    pools = {'mean_all': O_C.mean(0), 'sum_all': O_C.sum(0), 'mean_lig': O_C[:n_lig].mean(0),
             'mean_poc': O_C[n_lig:].mean(0)}
    for k, p in pools.items():
        out['head_' + k] = float(net.FinalOutput(net.OutputLayer(p[None]))[0, 0])
    out['head_pernode_sum'] = float(net.FinalOutput(net.OutputLayer(O_C)).sum())
    out['head_pernode_mean'] = float(net.FinalOutput(net.OutputLayer(O_C)).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crop', choices=['pocket10', 'full'], default='pocket10')
    ap.add_argument('--keep_h', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    net = load_model()
    cap = {}
    # capture the GATConv input = cat([O_C (complex-graph EGNN), O_LP (ligand/pocket-graph EGNN)]) per node
    net.FusionGraph[0].register_forward_pre_hook(lambda m, args: cap.__setitem__('x', args[0].detach().clone()))
    pids = pd.read_csv(PID_CSV)['pid'].astype(str).tolist()
    if a.limit:
        pids = pids[:a.limit]
    data, rows, fails = {}, [], {}
    t0 = time.time()
    for i, pid in enumerate(pids):
        try:
            lpos, lv, lel, lfn = ligand_inputs(pid)
            df, ppos, ah, rh, info = pocket_atoms(pid, lpos, a.crop, a.keep_h)
            if len(df) == 0:
                raise RuntimeError('empty pocket after crop')
            lp, pp = torch.from_numpy(lpos), torch.from_numpy(ppos)
            hl, hp = net.extract_features(lp, pp, torch.from_numpy(lv), torch.from_numpy(ah), torch.from_numpy(rh),
                                          torch.zeros(len(lp), dtype=torch.long), torch.zeros(len(pp), dtype=torch.long))
            O_C = torch.cat([hl, hp], 0)
            heavy = (df.Z > 1).values
            tok = hp.numpy()[heavy]
            pre = cap['x'][len(lp):].numpy()[heavy]
            dh = df[heavy]
            if not (np.isfinite(tok).all() and np.isfinite(pre).all()):
                raise RuntimeError('non-finite tokens')
            data[pid] = {'tokens': tok.astype(np.float16), 'tokens_prefusion': pre.astype(np.float32),
                         'chain': dh.chain.values.astype(str), 'resnum': dh.resnum.values.astype(int),
                         'icode': dh.icode.values.astype(str), 'atom_name': dh.atom_name.values.astype(str),
                         'resname': dh.resname.values.astype(str), 'altloc': dh.altloc.values.astype(str),
                         'pos': ppos[heavy].astype(np.float32)}
            r = dict(pid=pid, tok_within_std=float(tok.std(0).mean()), pre_within_std=float(pre.std(0).mean()), n_lig=len(lp), n_poc_input=len(pp), n_tok=int(heavy.sum()), lig_file=lfn,
                     coverage=heavy.sum() / max(1, info['n_heavy_all']), **info, **head_readouts(net, O_C, len(lp)))
            rows.append(r)
        except Exception as e:  # noqa: BLE001
            fails[pid] = f'{type(e).__name__}: {e}'
            print(f'FAIL {pid}: {fails[pid]}', flush=True)
        if (i + 1) % 50 == 0 or i + 1 == len(pids):
            print(f'[{i + 1}/{len(pids)}] ok={len(data)} fail={len(fails)} {time.time() - t0:.0f}s', flush=True)
    stats = pd.DataFrame(rows)
    meta = dict(model='IPNet (BAPNet) from IPDiff, pretrained_models/ipnet (epoch 155)',
                layer='BAPNet.extract_features output = FusionGraph[0] GATConv (heads=2, concat=False), per protein node',
                dim=128,
                tokens_prefusion='GATConv INPUT per protein node, float32 (values up to ~6e4 overflow fp16), 256-d = [ComplexesGraph EGNN out (128) | PocketGraph EGNN out (128)]',
                crop=a.crop, keep_h_in_input=a.keep_h, tokens_for='heavy atoms only (Z>1)',
                centering='pocket mean (remove_pocket_mean_batch_ligand, as in extract_features)',
                n_ok=len(data), n_fail=len(fails), fails=fails, runtime_s=time.time() - t0,
                per_pid_stats=stats)
    pd.to_pickle({'data': data, 'meta': meta}, a.out)
    stats.to_csv(a.out.replace('.pkl', '_stats.csv'), index=False)
    print(json.dumps({k: v for k, v in meta.items() if k not in ('per_pid_stats',)}, default=str)[:2000])


if __name__ == '__main__':
    main()
