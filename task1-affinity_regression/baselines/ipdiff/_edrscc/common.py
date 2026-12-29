"""Shared utilities: labels, splits, metrics, MLP head, seeding."""
import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from datasource import native_dir, LP_CSV as LP_LABELS, SPLITS_DIR as SPLIT_DIR, STRUCT_BASES as STRUCT_BASES, data_dir  # noqa: E402

DATA = data_dir('ipnet')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_lp_labels():
    import pandas as pd
    s = pd.read_csv(LP_LABELS, index_col=0)['value']
    return {str(k).lower(): float(v) for k, v in s.items()}


def load_split(tag):
    """tag in {lp_edrscc_v2, ..._cl1, ..._cl12, ..._cl123}. Returns dict split->[pids]."""
    import pandas as pd
    df = pd.read_csv(os.path.join(SPLIT_DIR, f'{tag}.csv'))
    out = {}
    for sp in ['train', 'val', 'test']:
        out[sp] = df[df.split == sp].pid.astype(str).tolist()
    return out


def load_casf():
    """Returns (all_pids, pK dict, nontrain_pids set)."""
    import pandas as pd
    df = pd.read_csv(os.path.join(SPLIT_DIR, 'casf2016_eval.csv'))
    pk = {str(r.pid): float(r.pK) for r in df.itertuples()}
    nontrain = set(str(r.pid) for r in df.itertuples() if int(r.in_v2train) == 0)
    return df.pid.astype(str).tolist(), pk, nontrain


def metrics(pred, y):
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return {
        'pearson': float(pearsonr(pred, y)[0]),
        'spearman': float(spearmanr(pred, y)[0]),
        'rmse': float(np.sqrt(np.mean((pred - y) ** 2))),
        'n': int(len(y)),
    }


def agg(seed_metric_list, keys=('pearson', 'spearman', 'rmse')):
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in seed_metric_list], dtype=np.float64)
        out[k] = {'mean': float(vals.mean()), 'std': float(vals.std())}
    return out


class MLPHead(nn.Module):
    """256 -> 256 -> 128 -> 1, ReLU, dropout 0.2 (pipeline-a probe head).

    Standardizes the input with train-set mean/std stored as buffers (important for
    sum-pooled IPNet features, whose magnitude scales with atom count).
    """
    def __init__(self, in_dim=256, drop=0.2):
        super().__init__()
        self.register_buffer('feat_mean', torch.zeros(in_dim))
        self.register_buffer('feat_std', torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(128, 1),
        )

    def set_scaler(self, mean, std):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=self.feat_mean.dtype))
        self.feat_std.copy_(torch.as_tensor(std, dtype=self.feat_std.dtype).clamp_min(1e-6))

    def forward(self, x):
        x = (x - self.feat_mean) / self.feat_std
        return self.net(x).squeeze(-1)


def train_head(Xtr, ytr, Xva, yva, seed, dev,
               epochs=300, patience=40, lr=1e-3, wd=1e-4, bs=128, in_dim=256):
    """Train MLPHead on cached features; early-stop on val RMSE. Returns best model."""
    set_seed(seed)
    model = MLPHead(in_dim=in_dim).to(dev)
    # fit standardizer on train features
    mean = np.asarray(Xtr, dtype=np.float64).mean(0)
    std = np.asarray(Xtr, dtype=np.float64).std(0)
    model.set_scaler(mean, std)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.MSELoss()

    Xtr = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
    ytr = torch.as_tensor(ytr, dtype=torch.float32, device=dev)
    Xva = torch.as_tensor(Xva, dtype=torch.float32, device=dev)
    yva = torch.as_tensor(yva, dtype=torch.float32, device=dev)
    n = Xtr.shape[0]

    best_val = float('inf')
    best_state = None
    bad = 0
    g = torch.Generator(device=dev); g.manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = lossf(out, ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(Xva)
            vrmse = torch.sqrt(lossf(vp, yva)).item()
        if vrmse < best_val - 1e-5:
            best_val = vrmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val


PREDS = os.path.join(native_dir("ipdiff"), "preds")


def write_preds(path, pids, pred, y):
    """Per-complex predictions (pid, pred, y), the input of task1-affinity_regression/baselines/evaluate.py."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('pid,pred,y\n')
        for p, a, b in zip(pids, pred, y):
            f.write(f'{p},{float(a)},{float(b)}\n')
    return path


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
    return path
