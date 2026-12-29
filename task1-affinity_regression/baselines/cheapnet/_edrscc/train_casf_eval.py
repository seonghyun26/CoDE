"""train_casf_eval.py — train CheapNet on lp_edrscc_v2 train, evaluate on CASF-2016.

HonestAffinity canonical-vs-non-train protocol:
  - Train: lp_edrscc_v2 train bucket  (data_lp_edrscc_v2/train)
  - Val:   lp_edrscc_v2 valid bucket  (data_lp_edrscc_v2/valid)  [early-stop]
  - Test:  CASF-214 (data_casf214/)
  - Reports "leaky" (all 214) and "nontrain" (124 with in_v2train=0)

Saves best-val checkpoints under ckpts_casf/ so seeds don't need to retrain from scratch.
Writes exps/task1/casf/CheapNet.json.

Run via:
    CUDA_VISIBLE_DEVICES=7 bash cheappy train_casf_eval.py --seeds 0 1 2
"""
import os, sys, json, time, random, argparse

# rdkit before torch (load-order: conda-forge libstdc++ must win)
from rdkit import Chem  # noqa: F401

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
REPO = os.path.dirname(os.path.dirname(os.path.dirname(CHEAP_ROOT)))
sys.path.insert(0, CROSS)

from CheapNet import CheapNet                               # noqa: E402
from dataset_CheapNet import GraphDataset, PLIDataLoader    # noqa: E402

sys.path.insert(0, os.path.dirname(CHEAP_ROOT))
from datasource import CASF_RESULTS, data_dir              # noqa: E402
V2_DATA = os.path.join(data_dir("cheapnet"), "data_lp_edrscc_v2")
CASF_DATA = os.path.join(data_dir("cheapnet"), "data_casf214")
GRAPH_TYPE = "Graph_CheapNet"
CASF_OUT = os.path.join(CASF_RESULTS, "CheapNet.json")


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


def run_seed(seed, args, v2_meta, casf_meta, device):
    seed_everything(seed)

    # ── datasets ──────────────────────────────────────────────────────────────
    train_df = pd.read_csv(os.path.join(V2_DATA, "train.csv"))
    valid_df = pd.read_csv(os.path.join(V2_DATA, "valid.csv"))
    casf_df  = pd.read_csv(os.path.join(CASF_DATA, "casf214.csv"))

    train_set = GraphDataset(os.path.join(V2_DATA, "train"), train_df,
                             graph_type=GRAPH_TYPE, create=False)
    valid_set = GraphDataset(os.path.join(V2_DATA, "valid"), valid_df,
                             graph_type=GRAPH_TYPE, create=False)
    # casf214.csv already has columns pdbid, -logKd/Ki, in_v2train
    casf_set  = GraphDataset(CASF_DATA, casf_df,
                             graph_type=GRAPH_TYPE, create=False)

    train_loader = PLIDataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                 num_workers=args.num_workers, drop_last=True)
    valid_loader = PLIDataLoader(valid_set, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)
    casf_loader  = PLIDataLoader(casf_set,  batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)

    # ── model ─────────────────────────────────────────────────────────────────
    num_clusters = v2_meta["num_clusters_train_median"]
    model = CheapNet(35, args.hidden, num_clusters, heads=args.heads, drop_rate=args.drop).to(device)
    max_num = max(600, v2_meta.get("max_nodes_total", 0),
                  casf_meta.get("max_nodes_total", 0))
    model.diffpool1.max_num = max_num
    model.diffpool2.max_num = max_num
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    ckpt_dir = os.path.join(HERE, "ckpts_casf")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"cheapnet_casf_seed{seed}.pt")

    # ── check existing checkpoint ──────────────────────────────────────────────
    if os.path.exists(ckpt_path) and not args.retrain:
        print(f"[seed {seed}] Loading checkpoint from {ckpt_path}", flush=True)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        best_val = float("inf")  # unknown
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-6)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                         factor=0.5, patience=50)
        criterion = nn.MSELoss()
        best_val, best_state, since_improve = float("inf"), None, 0

        print(f"[seed {seed}] params={n_params} max_num={max_num} clusters={num_clusters} "
              f"train={len(train_set)} valid={len(valid_set)} casf={len(casf_set)}", flush=True)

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
                print(f"  [seed {seed}] ep {epoch:3d}  val_rmse {vrmse:.4f}  "
                      f"val_r {vr:.4f}  best {best_val:.4f}  si {since_improve}", flush=True)

            if since_improve >= args.early_stop:
                print(f"  [seed {seed}] early stop ep {epoch} (best_val {best_val:.4f})", flush=True)
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        torch.save(model.state_dict(), ckpt_path)
        print(f"[seed {seed}] checkpoint -> {ckpt_path}", flush=True)

    # ── evaluate on CASF-214 ─────────────────────────────────────────────────
    cp, cl = predict(model, casf_loader, device)
    casf_ids = casf_set.complex_ids
    in_v2train = dict(zip(casf_df["pdbid"], casf_df["in_v2train"]))

    preds_all = [{"id": i, "pred": float(p), "label": float(l),
                  "in_v2train": in_v2train.get(i, -1)}
                 for i, p, l in zip(casf_ids, cp, cl)]

    # leaky = all 214
    leaky_m = score(cp, cl)
    leaky_m["n"] = len(cp)

    # nontrain = in_v2train == 0
    mask_nt = np.array([in_v2train.get(i, 0) == 0 for i in casf_ids])
    if mask_nt.sum() > 0:
        nt_m = score(cp[mask_nt], cl[mask_nt])
        nt_m["n"] = int(mask_nt.sum())
    else:
        nt_m = {"pearson": None, "spearman": None, "rmse": None, "n": 0}

    print(f"[seed {seed}] CASF-leaky (n={leaky_m['n']})  "
          f"r={leaky_m['pearson']:.4f}  rho={leaky_m['spearman']:.4f}  rmse={leaky_m['rmse']:.4f}",
          flush=True)
    print(f"[seed {seed}] CASF-nontrain (n={nt_m['n']})  "
          f"r={nt_m['pearson']:.4f}  rho={nt_m['spearman']:.4f}  rmse={nt_m['rmse']:.4f}",
          flush=True)

    return leaky_m, nt_m, preds_all, best_val, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--early_stop", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--heads", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--retrain", action="store_true",
                    help="retrain even if checkpoint exists")
    global CASF_DATA
    ap.add_argument("--out_dir", default=HERE)
    ap.add_argument("--casf_data", default=None, help="eval graph-data dir (override for holdout)")
    args = ap.parse_args()
    if args.casf_data:
        CASF_DATA = args.casf_data

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}", flush=True)

    v2_meta = json.load(open(os.path.join(V2_DATA, "meta.json")))
    casf_meta = json.load(open(os.path.join(CASF_DATA, "meta_casf214.json")))

    per_seed_leaky, per_seed_nt = [], []
    for seed in args.seeds:
        t0 = time.time()
        leaky_m, nt_m, preds_all, best_val, n_params = run_seed(
            seed, args, v2_meta, casf_meta, device)
        leaky_m["seed"] = seed
        nt_m["seed"] = seed
        per_seed_leaky.append(leaky_m)
        per_seed_nt.append(nt_m)
        elapsed = round((time.time() - t0) / 60, 1)
        print(f"[seed {seed}] done in {elapsed} min", flush=True)

        # save per-seed predictions
        pred_path = os.path.join(args.out_dir, f"preds_casf_seed{seed}.jsonl")
        with open(pred_path, "w") as f:
            for row in preds_all:
                f.write(json.dumps(row) + "\n")

    def agg(rows, key):
        vs = [r[key] for r in rows if r[key] is not None]
        return {"mean": float(np.mean(vs)), "std": float(np.std(vs))}

    def agg_n(rows):
        ns = [r["n"] for r in rows]
        assert len(set(ns)) == 1, f"n mismatch: {ns}"
        return ns[0]

    result = {
        "model": "CheapNet",
        "train": "lp_edrscc_v2 train",
        "seeds": args.seeds,
        "leaky": {
            "pearson":  agg(per_seed_leaky, "pearson"),
            "spearman": agg(per_seed_leaky, "spearman"),
            "rmse":     agg(per_seed_leaky, "rmse"),
            "n":        agg_n(per_seed_leaky),
        },
        "nontrain": {
            "pearson":  agg(per_seed_nt, "pearson"),
            "spearman": agg(per_seed_nt, "spearman"),
            "rmse":     agg(per_seed_nt, "rmse"),
            "n":        agg_n(per_seed_nt),
        },
        "per_seed": {
            "leaky":    per_seed_leaky,
            "nontrain": per_seed_nt,
        },
    }

    os.makedirs(os.path.dirname(CASF_OUT), exist_ok=True)
    with open(CASF_OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n=== CheapNet on CASF-2016 (train=lp_edrscc_v2, {len(args.seeds)} seeds) ===")
    print(f"LEAKY (n={result['leaky']['n']}):    "
          f"r={result['leaky']['pearson']['mean']:.4f}±{result['leaky']['pearson']['std']:.4f}  "
          f"rho={result['leaky']['spearman']['mean']:.4f}±{result['leaky']['spearman']['std']:.4f}  "
          f"rmse={result['leaky']['rmse']['mean']:.4f}±{result['leaky']['rmse']['std']:.4f}")
    print(f"NONTRAIN (n={result['nontrain']['n']}): "
          f"r={result['nontrain']['pearson']['mean']:.4f}±{result['nontrain']['pearson']['std']:.4f}  "
          f"rho={result['nontrain']['spearman']['mean']:.4f}±{result['nontrain']['spearman']['std']:.4f}  "
          f"rmse={result['nontrain']['rmse']['mean']:.4f}±{result['nontrain']['rmse']['std']:.4f}")
    print(f"\n-> {CASF_OUT}")


if __name__ == "__main__":
    main()
