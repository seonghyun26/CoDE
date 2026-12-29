"""probe_6set.py — 5-seed frozen-feature probe of ONE feature cache on the 6 canonical test
sets (FULL, CL3, CL3-ID60, CL3-ID30, CASF-nontrain, CASF-clean; CASF-leaky EXCLUDED), reporting
Pearson r / Spearman ρ / RMSE (mean ± std over seeds). This is the single-arm successor to the
retired tta_6set_probe.py — SAME protocol (casf-machinery ReLU MLP 128→64, MSE, early-stop on
v2-VAL Spearman) so numbers are comparable to the channel-ablation Table 2.

  CUDA_VISIBLE_DEVICES=1 python task1-affinity_regression/evals/probe_6set.py \
    --feat dataset/data/pdbbind/features/<cache>.pt --seeds 5 [--json out.json]
"""
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import os
import sys
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from probe_common_6set import (  # noqa: E402
    HP, MLP, load_feats, load_pK, v2_split, cohorts, metrics,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HEAD = "silu"


class MLPSiLU(nn.Module):
    """Paper probe head (appx/2_method.tex): 640→h→1 single-hidden, SiLU, dropout."""
    def __init__(self, d, h, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Dropout(p), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _make_head(d):
    return MLPSiLU(d, HP["hidden"], HP["dropout"]) if HEAD == "silu" \
        else MLP(d, HP["hidden"], HP["dropout"])


def train_predict(feats, pK, v2, test_pids, seed):
    """Train MLP on v2 train, early-stop on v2 val Spearman, predict `test_pids`. mse loss.
    Identical to the retired tta_6set_probe.train_predict."""
    torch.manual_seed(seed); np.random.seed(seed)
    loss_fn = nn.MSELoss()

    def arrs(pids):
        pids = [p for p in pids if p in feats and p in pK]
        X = np.stack([feats[p] for p in pids]).astype(np.float32)
        y = np.array([pK[p] for p in pids], dtype=np.float32)
        return X, y, pids

    tr = [p for p, s in v2.items() if s == "train"]
    va = [p for p, s in v2.items() if s == "val"]
    Xtr, ytr, _ = arrs(tr)
    Xva, yva, _ = arrs(va)
    Xte, yte, te_pids = arrs(test_pids)

    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    ym, ys = float(ytr.mean()), float(ytr.std() + 1e-6)
    prep = lambda X: torch.tensor((X - mu) / sd, device=DEVICE)
    Xtr_t, Xva_t, Xte_t = prep(Xtr), prep(Xva), prep(Xte)
    ytr_t = torch.tensor((ytr - ym) / ys, device=DEVICE)

    model = _make_head(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    best, best_state, bad = -1e9, None, 0
    n = Xtr_t.size(0)
    for _ in range(HP["epochs"]):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, HP["bs"]):
            idx = perm[i:i + HP["bs"]]
            if idx.numel() < 4:
                continue
            opt.zero_grad()
            loss_fn(model(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva_t).cpu().numpy() * ys + ym
        vs = float(spearmanr(pv, yva).statistic)
        if not np.isfinite(vs):
            vs = -1.0
        if vs > best + 1e-4:
            best, best_state, bad = vs, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= HP["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pte = model(Xte_t).cpu().numpy() * ys + ym
    return dict(zip(te_pids, pte)), dict(zip(te_pids, yte)), float(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--name", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--head", choices=["silu", "relu"], default="silu",
                    help="silu = paper head 640→128→1 SiLU (default); relu = casf 128→64 tapered")
    args = ap.parse_args()
    global HEAD
    HEAD = args.head

    pK, v2 = load_pK(), v2_split()
    coh = cohorts(v2)
    order = ["FULL", "CL3", "CL3-ID60", "CL3-ID30", "CASF-nontrain", "CASF-clean"]
    test_pool = set().union(*coh.values())
    print(f"cache={args.name or args.feat.split('/')[-1]}  device={DEVICE}  seeds={args.seeds}")
    print("cohorts:", {c: len(s) for c, s in coh.items()}, "\n")

    feats = load_feats(args.feat)
    per = {c: [] for c in order}
    val_rhos = []
    for s in range(args.seeds):
        pred, ytrue, val_rho = train_predict(feats, pK, v2, test_pool, s)
        val_rhos.append(val_rho)
        for c in order:
            m = metrics(pred, ytrue, coh[c])
            if m:
                per[c].append(m)

    agg = {}
    print(f"{'cohort':<15}{'n':>5}   {'Pearson r':>16}   {'Spearman ρ':>16}   {'RMSE':>16}")
    print("-" * 76)
    for c in order:
        a = np.array(per[c])
        r = (a[:, 0].mean(), a[:, 0].std())
        rho = (a[:, 1].mean(), a[:, 1].std())
        rmse = (a[:, 2].mean(), a[:, 2].std())
        n = int(a[0, 3])
        agg[c] = {"n": n, "pearson": r, "spearman": rho, "rmse": rmse}
        print(f"{c:<15}{n:>5}   {r[0]:>7.3f}±{r[1]:.3f}   {rho[0]:>7.3f}±{rho[1]:.3f}   "
              f"{rmse[0]:>7.3f}±{rmse[1]:.3f}")
    mean6 = np.mean([agg[c]['spearman'][0] for c in order])
    val_rho = (float(np.mean(val_rhos)), float(np.std(val_rhos)))
    print("-" * 76)
    print(f"6-set mean ρ = {mean6:.4f}   |   v2-VAL ρ = {val_rho[0]:.4f}±{val_rho[1]:.3f} (selection metric)")

    if args.json:
        out = {c: {"n": agg[c]["n"],
                   "pearson": list(agg[c]["pearson"]),
                   "spearman": list(agg[c]["spearman"]),
                   "rmse": list(agg[c]["rmse"])} for c in order}
        out["_mean6_rho"] = float(mean6)
        out["_val_rho"] = list(val_rho)
        json.dump(out, open(args.json, "w"), indent=1)
        print(f"saved → {args.json}")


if __name__ == "__main__":
    main()
