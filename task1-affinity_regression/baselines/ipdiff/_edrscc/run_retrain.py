"""
Pipeline (b): IPNet_retrain — BAPNet architecture, random init, trained end-to-end
on lp_edrscc_v2 (and each CL tier) TRAIN, MSE on pK, AdamW, early-stop on val, 3 seeds.
CASF: train on lp_edrscc_v2 train, predict all 214.

Writes:
  _edrscc/results_IPNet_retrain_<tier>.json
  exps/task1/casf/IPNet_retrain.json
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _edrscc.common import (load_lp_labels, load_split, load_casf, metrics, agg,
                            set_seed, write_json, write_preds, PREDS)
from _edrscc.model_trainable import TrainableIPNet

HERE = os.path.dirname(os.path.abspath(__file__))
from _edrscc.common import DATA  # noqa: E402
import model_store  # noqa: E402
TENSORS = os.path.join(DATA, 'tensors_all.pt')
CASF_DIR = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', 'exps', 'task1', 'casf'))
SEEDS = [0, 1, 2, 3, 4]
LP_TIERS = ['lp_edrscc_v2', 'lp_edrscc_v2_cl1', 'lp_edrscc_v2_cl12', 'lp_edrscc_v2_cl123']

EPOCHS = 25
PATIENCE = 5
LR = 8e-4
WD = 1e-5
VAL_EVERY = 2     # validate every N epochs
BS = 8            # effective batch (gradient accumulation over atom-budget micros)
BUDGET = 1200     # atoms per micro-batch; big complexes run solo (grad-ckpt keeps
                  # even the ~1060-atom max under ~6 GB)


def load_tensors(path=TENSORS):
    return torch.load(path)['tensors']


def collate(pids, tensors, labels, dev):
    """Concatenate a batch of complexes into masked graph tensors."""
    lc, pc, la, pa, pr, lm, pm, ys = [], [], [], [], [], [], [], []
    gid = 0
    for p in pids:
        t = tensors[p]
        nl = t['lig_coords'].shape[0]
        npoc = t['pocket_coords'].shape[0]
        lc.append(torch.from_numpy(t['lig_coords']))
        pc.append(torch.from_numpy(t['pocket_coords']))
        la.append(torch.from_numpy(t['lig_a_hidx']))
        pa.append(torch.from_numpy(t['pocket_a_hidx']))
        pr.append(torch.from_numpy(t['pocket_r_hidx']))
        lm.append(torch.full((nl,), gid, dtype=torch.long))
        pm.append(torch.full((npoc,), gid, dtype=torch.long))
        ys.append(labels[p])
        gid += 1
    return (torch.cat(lc).to(dev), torch.cat(pc).to(dev), torch.cat(la).to(dev),
            torch.cat(pa).to(dev), torch.cat(pr).to(dev), torch.cat(lm).to(dev),
            torch.cat(pm).to(dev), torch.tensor(ys, dtype=torch.float32, device=dev))


def valid_pids(pids, tensors, labels):
    return [p for p in pids if p in tensors and p in labels]


def _atom_batches(pids, tensors, budget=1500):
    """Group pids into batches whose summed (n_lig+n_poc) <= budget, so
    fully-connected graph memory stays bounded. Complexes larger than budget
    go solo."""
    batches, cur, cur_n = [], [], 0
    for p in pids:
        t = tensors[p]
        n = t['lig_coords'].shape[0] + t['pocket_coords'].shape[0]
        if cur and cur_n + n > budget:
            batches.append(cur); cur, cur_n = [], 0
        cur.append(p); cur_n += n
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def predict(model, pids, tensors, labels, dev, budget=BUDGET):
    model.eval()
    preds, ys = [], []
    for chunk in _atom_batches(pids, tensors, budget):
        lc, pc, la, pa, pr, lm, pm, y = collate(chunk, tensors, labels, dev)
        out = model(lc, pc, la, pa, pr, lm, pm)
        preds.append(out.cpu().numpy()); ys.append(y.cpu().numpy())
    return np.concatenate(preds), np.concatenate(ys)


def train_one(train_pids, val_pids, tensors, labels, seed, dev):
    set_seed(seed)
    model = TrainableIPNet(hidden_nf=128).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.MSELoss()
    rng = np.random.RandomState(seed)

    best_val = float('inf'); best_state = None; bad = 0
    tp = list(train_pids)
    for ep in range(EPOCHS):
        t_ep = time.time()
        model.train()
        rng.shuffle(tp)
        # atom-budget micro-batches; accumulate ~BS complexes per optimizer step
        micro = _atom_batches(tp, tensors, budget=BUDGET)
        opt.zero_grad()
        seen = 0
        for j, chunk in enumerate(micro):
            lc, pc, la, pa, pr, lm, pm, y = collate(chunk, tensors, labels, dev)
            out = model(lc, pc, la, pa, pr, lm, pm)
            # per-sample-mean loss, scaled so accumulation ≈ mean over the window
            loss = lossf(out, y) * (len(chunk) / BS)
            loss.backward()
            seen += len(chunk)
            if seen >= BS or j == len(micro) - 1:
                opt.step(); opt.zero_grad(); seen = 0
        # validate every VAL_EVERY epochs (and always on the last one)
        if (ep + 1) % VAL_EVERY != 0 and ep != EPOCHS - 1:
            print(f'    seed{seed} ep{ep} train {time.time()-t_ep:.0f}s', flush=True)
            continue
        vp, vy = predict(model, val_pids, tensors, labels, dev)
        vrmse = float(np.sqrt(np.mean((vp - vy) ** 2)))
        print(f'    seed{seed} ep{ep} val_rmse {vrmse:.3f} best {min(vrmse,best_val):.3f} '
              f'({time.time()-t_ep:.0f}s)', flush=True)
        if vrmse < best_val - 1e-5:
            best_val = vrmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val, n_params


def run_lp_tier(tier, tensors, labels, dev):
    sp = load_split(tier)
    tr = valid_pids(sp['train'], tensors, labels)
    va = valid_pids(sp['val'], tensors, labels)
    te = valid_pids(sp['test'], tensors, labels)

    per_seed = []; n_params = None
    for s in SEEDS:
        t0 = time.time()
        model, bval, n_params = train_one(tr, va, tensors, labels, s, dev)
        model_store.save_state("ipnet_scratch", tier, s, {k: v.detach().cpu() for k, v in model.state_dict().items()},
                               "ipnet.pt", config={"hidden_nf": 128, "lr": LR, "weight_decay": WD, "budget": BUDGET})
        pred, y = predict(model, te, tensors, labels, dev)
        write_preds(os.path.join(PREDS, 'scratch', tier, f'IPNet_scratch_seed{s}.csv'), te, pred, y)
        m = metrics(pred, y)
        m['best_val_rmse'] = float(bval)
        m['seed'] = s
        m['minutes'] = round((time.time() - t0) / 60, 1)
        per_seed.append(m)
        print(f'  [{tier} seed {s}] r={m["pearson"]:.3f} rho={m["spearman"]:.3f} '
              f'rmse={m["rmse"]:.3f} ({m["minutes"]}min)')

    res = {
        'model': 'IPNet_retrain', 'split': tier, 'tag': tier, 'seeds': SEEDS,
        **agg(per_seed), 'per_seed': per_seed,
        'n_test': int(len(te)), 'n_train': int(len(tr)), 'n_params': int(n_params),
    }
    out = os.path.join(os.path.dirname(PREDS), '_edrscc', f'results_IPNet_retrain_{tier}.json')
    write_json(out, res)
    print(f'[{tier}] test n={len(te)} r={res["pearson"]["mean"]:.3f}±{res["pearson"]["std"]:.3f} '
          f'rho={res["spearman"]["mean"]:.3f} rmse={res["rmse"]["mean"]:.3f} -> {out}')
    return res


def run_casf(tensors, labels, dev):
    sp = load_split('lp_edrscc_v2')
    tr = valid_pids(sp['train'], tensors, labels)
    va = valid_pids(sp['val'], tensors, labels)
    casf_pids, casf_pk, nontrain = load_casf()
    ev = valid_pids(casf_pids, tensors, casf_pk)
    missing = [p for p in casf_pids if p not in set(ev)]
    if missing:
        print(f'  CASF missing {len(missing)}: {missing[:10]}')

    leaky_ms, nontrain_ms = [], []
    for s in SEEDS:
        model, _, _ = train_one(tr, va, tensors, labels, s, dev)
        model_store.save_state("ipnet_scratch", "lp_edrscc_v2", s,
                               {k: v.detach().cpu() for k, v in model.state_dict().items()}, "ipnet.pt",
                               config={"hidden_nf": 128, "lr": LR, "weight_decay": WD, "budget": BUDGET},
                               sub="casf")
        pred, y = predict(model, ev, tensors, casf_pk, dev)
        write_preds(os.path.join(CASF_DIR, f'IPNet_scratch_casf2016_preds_seed{s}.csv'), ev, pred, y)
        leaky_ms.append(metrics(pred, y))
        nt = np.array([p in nontrain for p in ev])
        nontrain_ms.append(metrics(pred[nt], y[nt]))

    res = {
        'model': 'IPNet_retrain',
        'train': 'lp_edrscc_v2 train (BAPNet random-init, end-to-end, 3 seeds)',
        'seeds': SEEDS,
        'leaky': {**agg(leaky_ms), 'n': int(leaky_ms[0]['n'])},
        'nontrain': {**agg(nontrain_ms), 'n': int(nontrain_ms[0]['n'])},
        'per_seed': {
            'leaky': [{**m, 'seed': s} for m, s in zip(leaky_ms, SEEDS)],
            'nontrain': [{**m, 'seed': s} for m, s in zip(nontrain_ms, SEEDS)],
        },
    }
    out = os.path.join(CASF_DIR, 'IPNet_retrain.json')
    write_json(out, res)
    print(f'[CASF] leaky n={res["leaky"]["n"]} r={res["leaky"]["pearson"]["mean"]:.3f} '
          f'rho={res["leaky"]["spearman"]["mean"]:.3f} | nontrain n={res["nontrain"]["n"]} '
          f'r={res["nontrain"]["pearson"]["mean"]:.3f} rho={res["nontrain"]["spearman"]["mean"]:.3f} -> {out}')
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='comma list: tiers and/or "casf"')
    ap.add_argument('--tensors', default=TENSORS,
                    help='tensor cache to use (default: tensors_all.pt)')
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tensors = load_tensors(args.tensors)
    labels = load_lp_labels()
    print(f'loaded {len(tensors)} tensors')
    todo = args.only.split(',') if args.only else (LP_TIERS + ['casf'])
    # --only may name any frozen split CSV, not just the historical LP tiers.
    # This is used for CleanSplit/CASF-2016 (clean_ed_v1_indep).
    for tier in todo:
        if tier != 'casf':
            run_lp_tier(tier, tensors, labels, dev)
    if 'casf' in todo:
        run_casf(tensors, labels, dev)


if __name__ == '__main__':
    main()
