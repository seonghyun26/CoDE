"""train_edrscc.py — train + evaluate CheapNet on a frozen voxbind split.

Self-contained adaptation of CheapNet/cross_dataset/train.py to OUR 3-bucket split
(train/valid/test) with fixed seeds for a Table-1 baseline. Drops the GIGN
``config/`` + ``log/`` dependencies (not shipped in the repo; they live in the
gdown data zip); everything else — model, graph format, HIL message passing,
DiffPool cluster-attention, Adam + ReduceLROnPlateau, early-stop on val RMSE — is
the upstream recipe. Reports Pearson r / Spearman rho / RMSE on the test bucket,
mean +/- std over seeds, and writes per-seed prediction jsonls, mirroring the GET
baseline (task1-affinity_regression/baselines/get/_edrscc).

Run in the `cheapcross` conda env after make_data.py, e.g.:
    CUDA_VISIBLE_DEVICES=0 python train_edrscc.py --data_root data --seeds 0 1 2
"""
import os
import sys
import json
import time
import random
import argparse

# Import rdkit (via CheapNet's dataset module) BEFORE torch so the conda-forge
# libstdc++ (CXXABI_1.3.15, needed by boost) loads first. Belt-and-suspenders with
# the `cheappy` LD_LIBRARY_PATH wrapper — either alone fixes the load-order clash.
from rdkit import Chem  # noqa: F401,E402

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error

HERE = os.path.dirname(os.path.abspath(__file__))
CHEAP_ROOT = os.path.dirname(HERE)
CROSS = os.path.join(CHEAP_ROOT, "cross_dataset")
sys.path.insert(0, CROSS)
from CheapNet import CheapNet                              # noqa: E402
from dataset_CheapNet import GraphDataset, PLIDataLoader   # noqa: E402
sys.path.insert(0, os.path.dirname(CHEAP_ROOT))
import model_store  # noqa: E402


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, labels = [], []
    for data in loader:
        data = data.to(device)
        preds.append(model(data).detach().cpu().numpy())
        labels.append(data.y.detach().cpu().numpy())
    model.train()
    return np.concatenate(preds), np.concatenate(labels)


def score(pred, label):
    r = float(np.corrcoef(pred, label)[0, 1])
    rho = float(spearmanr(pred, label).correlation)
    rmse = float(np.sqrt(mean_squared_error(label, pred)))
    return {"pearson": r, "spearman": rho, "rmse": rmse}


def load_sets(data_root, graph_type):
    sets, loaders_df = {}, {}
    for bucket in ("train", "valid", "test"):
        df = pd.read_csv(os.path.join(data_root, f"{bucket}.csv"))
        ds = GraphDataset(os.path.join(data_root, bucket), df, graph_type=graph_type, create=False)
        sets[bucket] = ds
        loaders_df[bucket] = df
    return sets, loaders_df


def run_seed(seed, args, meta, device):
    seed_everything(seed)
    sets, _ = load_sets(args.data_root, meta["graph_type"])
    train_loader = PLIDataLoader(sets["train"], batch_size=args.batch_size, shuffle=True,
                                 num_workers=args.num_workers, drop_last=True)
    valid_loader = PLIDataLoader(sets["valid"], batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)
    test_loader = PLIDataLoader(sets["test"], batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers)

    num_clusters = args.num_clusters or meta["num_clusters_train_median"]
    model = CheapNet(35, args.hidden, num_clusters, heads=args.heads, drop_rate=args.drop).to(device)
    # DiffPool densifies each complex to max_num nodes; ensure it covers the largest complex.
    max_num = max(600, int(meta.get("max_nodes_total", 0)))
    model.diffpool1.max_num = max_num
    model.diffpool2.max_num = max_num
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=50)
    criterion = nn.MSELoss()

    best_val, best_state, since_improve = float("inf"), None, 0
    print(f"[seed {seed}] params={n_params} max_num={max_num} clusters={num_clusters} "
          f"train={len(sets['train'])} valid={len(sets['valid'])} test={len(sets['test'])}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        for data in train_loader:
            data = data.to(device)
            loss = criterion(model(data), data.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        vp, vl = predict(model, valid_loader, device)
        vrmse = float(np.sqrt(mean_squared_error(vl, vp)))
        scheduler.step(vrmse)
        if vrmse < best_val - 1e-5:
            best_val = vrmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            since_improve = 0
        else:
            since_improve += 1
        if epoch % 10 == 0 or since_improve == 0:
            vr = float(np.corrcoef(vp, vl)[0, 1])
            print(f"  [seed {seed}] ep {epoch:3d}  val_rmse {vrmse:.4f}  val_r {vr:.4f}  "
                  f"best {best_val:.4f}  since_improve {since_improve}", flush=True)
        if since_improve >= args.early_stop:
            print(f"  [seed {seed}] early stop at epoch {epoch} (best val_rmse {best_val:.4f})", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model_store.save_state("cheapnet", args.tag, seed,
                           {k: v.detach().cpu() for k, v in model.state_dict().items()}, "cheapnet.pt",
                           config={**vars(args), "num_clusters": num_clusters, "max_num": max_num})
    tp, tl = predict(model, test_loader, device)
    m = score(tp, tl)
    m["best_val_rmse"] = best_val
    m["n_params"] = n_params
    ids = sets["test"].complex_ids
    preds = [{"id": i, "pred": float(p), "label": float(l)} for i, p, l in zip(ids, tp, tl)]
    return m, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.join(os.path.dirname(CHEAP_ROOT), "data", "cheapnet",
                                                        "data_lp_edrscc_v2"))
    ap.add_argument("--out_dir", default=HERE)
    ap.add_argument("--tag", default="edrscc", help="label for output files (split identifier)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    # upstream GIGN/CheapNet cross_dataset config (config/TrainConfig_*.json):
    # epochs 800, early_stop 100, batch 128; lr 5e-4 (GIGN default). Scheduler
    # patience 50 needs early_stop > 50 to let the first LR halving take effect.
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--early_stop", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--heads", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--num_clusters", type=int, nargs=2, default=None,
                    help="override [lig,pro] cluster counts (default: train-median from meta.json)")
    args = ap.parse_args()

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(os.path.join(args.data_root, "meta.json")))
    print(f"data_root={args.data_root} split={meta.get('split')} device={device} "
          f"counts={meta.get('counts')}", flush=True)

    per_seed = []
    for seed in args.seeds:
        t0 = time.time()
        m, preds = run_seed(seed, args, meta, device)
        m["seed"] = seed
        m["minutes"] = round((time.time() - t0) / 60, 1)
        per_seed.append(m)
        with open(os.path.join(args.out_dir, f"preds_{args.tag}_seed{seed}.jsonl"), "w") as f:
            for row in preds:
                f.write(json.dumps(row) + "\n")
        print(f"[seed {seed}] TEST  r={m['pearson']:.4f}  rho={m['spearman']:.4f}  "
              f"rmse={m['rmse']:.4f}  ({m['minutes']} min)", flush=True)

    def agg(key):
        v = np.array([m[key] for m in per_seed])
        return {"mean": float(v.mean()), "std": float(v.std())}
    summary = {
        "split": meta.get("split"), "tag": args.tag, "seeds": args.seeds,
        "config": {"epochs": args.epochs, "early_stop": args.early_stop,
                   "batch_size": args.batch_size, "lr": args.lr, "hidden": args.hidden,
                   "heads": args.heads, "drop": args.drop,
                   "num_clusters": args.num_clusters or meta["num_clusters_train_median"]},
        "per_seed": per_seed,
        "pearson": agg("pearson"), "spearman": agg("spearman"), "rmse": agg("rmse"),
        "n_params": per_seed[0]["n_params"] if per_seed else None,
    }
    out = os.path.join(args.out_dir, f"results_{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print("\n=== CheapNet on", meta.get("split"), "— test, "
          f"{len(args.seeds)}-seed mean +/- std ===")
    print(f"  Pearson  r   = {summary['pearson']['mean']:.4f} +/- {summary['pearson']['std']:.4f}")
    print(f"  Spearman rho = {summary['spearman']['mean']:.4f} +/- {summary['spearman']['std']:.4f}")
    print(f"  RMSE         = {summary['rmse']['mean']:.4f} +/- {summary['rmse']['std']:.4f}")
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
