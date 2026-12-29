"""dump_cl123_preds.py — dump IPNet per-complex predictions on the CL3 (lp_edrscc_v2_cl123)
TEST set, for both variants, so Table-1b protein-novelty cohorts (cl123_test_novel60/30) can be
scored the same way as every other baseline (task1-affinity_regression/baselines/casf/fill_cl123_novelty.py).

  IPNet (frozen)  — cached feats_all.pt + MLP head retrained on cl123 train (5 seeds), CPU.
  IPNet (scratch) — BAPNet re-init, end-to-end retrained on cl123 train (5 seeds), GPU.

Writes  task1-affinity_regression/baselines/ipdiff/_edrscc/cl123_preds/IPNet_{frozen,scratch}_cl123_seed{S}.csv  (pid,pred,y),
the exact `pid,pred,y` schema fill_cl123_novelty.py's csv_seeds() reads.

Run from task1-affinity_regression/baselines/ipdiff:
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 \
      python -u _edrscc/dump_cl123_preds.py
"""
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _edrscc.common import load_lp_labels, load_split, train_head
from _edrscc import run_frozen, run_retrain

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'cl123_preds')
os.makedirs(OUT_DIR, exist_ok=True)
TIER = 'lp_edrscc_v2_cl123'
SEEDS = [0, 1, 2, 3, 4]


def write_csv(path, pids, pred, y):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['pid', 'pred', 'y'])
        for p, pr, yy in zip(pids, pred, y):
            w.writerow([p, float(pr), float(yy)])
    print(f'    wrote {path} (n={len(pids)})', flush=True)


def dump_frozen():
    dev = 'cpu'
    torch.set_num_threads(4)
    feats = torch.load(run_frozen.FEATS)['feats']
    labels = load_lp_labels()
    sp = load_split(TIER)
    Xtr, ytr, _ = run_frozen.stack(sp['train'], feats, labels)
    Xva, yva, _ = run_frozen.stack(sp['val'], feats, labels)
    Xte, yte, keep_te = run_frozen.stack(sp['test'], feats, labels)
    print(f'[frozen] cl123 train={len(Xtr)} val={len(Xva)} test={len(keep_te)}', flush=True)
    for s in SEEDS:
        model, bval = train_head(Xtr, ytr, Xva, yva, s, dev)
        model.eval()
        with torch.no_grad():
            pred = model(torch.as_tensor(Xte, dtype=torch.float32, device=dev)).cpu().numpy()
        write_csv(os.path.join(OUT_DIR, f'IPNet_frozen_cl123_seed{s}.csv'), keep_te, pred, yte)


def dump_scratch():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tensors = run_retrain.load_tensors()
    labels = load_lp_labels()
    sp = load_split(TIER)
    tr = run_retrain.valid_pids(sp['train'], tensors, labels)
    va = run_retrain.valid_pids(sp['val'], tensors, labels)
    te = run_retrain.valid_pids(sp['test'], tensors, labels)
    print(f'[scratch] cl123 train={len(tr)} val={len(va)} test={len(te)} dev={dev}', flush=True)
    for s in SEEDS:
        model, bval, _ = run_retrain.train_one(tr, va, tensors, labels, s, dev)
        pred, y = run_retrain.predict(model, te, tensors, labels, dev)
        write_csv(os.path.join(OUT_DIR, f'IPNet_scratch_cl123_seed{s}.csv'), te, pred, y)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if which in ('frozen', 'both'):
        dump_frozen()
    if which in ('scratch', 'both'):
        dump_scratch()
    print('DONE', flush=True)
