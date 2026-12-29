"""
Pipeline (a): IPNet_frozen — frozen pretrained IPNet features + trained MLP head.

For each LP tier: train head on {tier} train, early-stop on {tier} val, eval on {tier} test.
For CASF: train head on lp_edrscc_v2 train (standardized like the other CASF baselines),
          predict all 214, report leaky(214) + nontrain(124).

Writes:
  _edrscc/results_IPNet_frozen_<tier>.json           (per LP tier)
  exps/task1/casf/IPNet_frozen.json                          (CASF)
"""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _edrscc.common import (load_lp_labels, load_split, load_casf, metrics, agg,
                            train_head, write_json, write_preds, PREDS)

HERE = os.path.dirname(os.path.abspath(__file__))
from _edrscc.common import DATA  # noqa: E402
import model_store  # noqa: E402
FEATS = os.path.join(DATA, 'feats_all.pt')
CASF_DIR = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', 'exps', 'task1', 'casf'))
SEEDS = [0, 1, 2, 3, 4]
LP_TIERS = ['lp_edrscc_v2', 'lp_edrscc_v2_cl1', 'lp_edrscc_v2_cl12', 'lp_edrscc_v2_cl123']


def get_feats():
    d = torch.load(FEATS)
    return d['feats']


def stack(pids, feats, labels):
    X, y, keep = [], [], []
    for p in pids:
        if p in feats and p in labels:
            X.append(feats[p]); y.append(labels[p]); keep.append(p)
    return np.stack(X).astype(np.float32), np.asarray(y, np.float32), keep


def run_lp_tier(tier, feats, labels, dev):
    sp = load_split(tier)
    Xtr, ytr, _ = stack(sp['train'], feats, labels)
    Xva, yva, _ = stack(sp['val'], feats, labels)
    Xte, yte, keep_te = stack(sp['test'], feats, labels)

    per_seed = []
    for s in SEEDS:
        model, bval = train_head(Xtr, ytr, Xva, yva, s, dev)
        model_store.save_state("ipnet_frozen", tier, s, {k: v.detach().cpu() for k, v in model.state_dict().items()},
                               "head.pt", config={"features": FEATS, "head": "_edrscc/common.py train_head defaults"})
        model.eval()
        with torch.no_grad():
            pred = model(torch.as_tensor(Xte, dtype=torch.float32, device=dev)).cpu().numpy()
        write_preds(os.path.join(PREDS, 'frozen', tier, f'IPNet_frozen_seed{s}.csv'), keep_te, pred, yte)
        m = metrics(pred, yte)
        m['best_val_rmse'] = float(bval)
        m['seed'] = s
        per_seed.append(m)

    res = {
        'model': 'IPNet_frozen',
        'split': tier,
        'tag': tier,
        'seeds': SEEDS,
        **agg(per_seed),
        'per_seed': per_seed,
        'n_test': int(len(yte)),
        'n_train': int(len(ytr)),
    }
    out = os.path.join(os.path.dirname(PREDS), '_edrscc', f'results_IPNet_frozen_{tier}.json')
    write_json(out, res)
    print(f'[{tier}] test n={len(yte)} '
          f"r={res['pearson']['mean']:.3f}±{res['pearson']['std']:.3f} "
          f"rho={res['spearman']['mean']:.3f} rmse={res['rmse']['mean']:.3f} -> {out}")
    return res


def run_casf(feats, labels, dev):
    # train head on lp_edrscc_v2 train/val; predict all CASF 214
    sp = load_split('lp_edrscc_v2')
    Xtr, ytr, _ = stack(sp['train'], feats, labels)
    Xva, yva, _ = stack(sp['val'], feats, labels)

    casf_pids, casf_pk, nontrain = load_casf()
    Xall, yall, keep = stack(casf_pids, feats, casf_pk)
    keep_set = set(keep)
    missing = [p for p in casf_pids if p not in keep_set]
    if missing:
        print(f'  CASF missing feats/labels for {len(missing)}: {missing[:10]}')

    leaky_ms, nontrain_ms = [], []
    for s in SEEDS:
        model, _ = train_head(Xtr, ytr, Xva, yva, s, dev)
        model_store.save_state("ipnet_frozen", "lp_edrscc_v2", s,
                               {k: v.detach().cpu() for k, v in model.state_dict().items()}, "head.pt",
                               config={"features": FEATS, "head": "_edrscc/common.py train_head defaults"},
                               sub="casf")
        model.eval()
        with torch.no_grad():
            pred = model(torch.as_tensor(Xall, dtype=torch.float32, device=dev)).cpu().numpy()
        write_preds(os.path.join(CASF_DIR, f'IPNet_frozen_casf2016_preds_seed{s}.csv'), keep, pred, yall)
        # leaky = all evaluable; nontrain = subset with in_v2train==0
        leaky_ms.append(metrics(pred, yall))
        nt_mask = np.array([p in nontrain for p in keep])
        nontrain_ms.append(metrics(pred[nt_mask], yall[nt_mask]))

    res = {
        'model': 'IPNet_frozen',
        'train': 'lp_edrscc_v2 train (frozen IPNet features + MLP head, 3 seeds)',
        'seeds': SEEDS,
        'leaky': {**agg(leaky_ms), 'n': int(leaky_ms[0]['n'])},
        'nontrain': {**agg(nontrain_ms), 'n': int(nontrain_ms[0]['n'])},
        'per_seed': {
            'leaky': [{**m, 'seed': s} for m, s in zip(leaky_ms, SEEDS)],
            'nontrain': [{**m, 'seed': s} for m, s in zip(nontrain_ms, SEEDS)],
        },
    }
    out = os.path.join(CASF_DIR, 'IPNet_frozen.json')
    write_json(out, res)
    print(f"[CASF] leaky n={res['leaky']['n']} r={res['leaky']['pearson']['mean']:.3f} "
          f"rho={res['leaky']['spearman']['mean']:.3f} | "
          f"nontrain n={res['nontrain']['n']} r={res['nontrain']['pearson']['mean']:.3f} "
          f"rho={res['nontrain']['spearman']['mean']:.3f} -> {out}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='comma list: tiers and/or "casf"')
    args = ap.parse_args()
    todo = args.only.split(',') if args.only else (LP_TIERS + ['casf'])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    feats = get_feats()
    labels = load_lp_labels()
    print(f'loaded {len(feats)} cached feats')
    for tier in todo:
        if tier == 'casf':
            run_casf(feats, labels, dev)
        else:
            run_lp_tier(tier, feats, labels, dev)


if __name__ == '__main__':
    main()
