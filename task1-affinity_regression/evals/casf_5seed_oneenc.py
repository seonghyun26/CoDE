"""casf_5seed_oneenc.py — run the canonical CASF-2016 5-seed probe on ONE arbitrary encoder.

Reuses the exact machinery from casf_5seed.py / probe_casf_100m_mask075.py
(train head on lp_edrscc_v2 train, predict CASF, report leaky/nontrain/clean
pearson·spearman·rmse mean±std over seeds) but points at a single feature bundle
given by --feat, instead of the hardcoded SINGLES dict. Non-destructive helper.

    cd task1-affinity_regression && CUDA_VISIBLE_DEVICES=1 python evals/casf_5seed_oneenc.py \
        --feat atomblob_density_gradmag_e99_v5_260623_ar_cvit_c1_g742.pt \
        --label goodvina_c1_g742_e99 --seeds 5
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from probe_casf_100m_mask075 import (  # noqa: E402
    build_loss, casf_eval, load_pK, v2_split,
)
from casf_5seed import load_feats_basename, run_condition  # noqa: E402

torch.set_num_threads(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True, help="feature bundle basename under dataset/data/pdbbind/features/")
    ap.add_argument("--label", default="oneenc")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--losses", default="mse,mse+corr")
    ap.add_argument("--aux_weight", type=float, default=5.0)
    args = ap.parse_args()

    pK, v2 = load_pK(), v2_split()
    casf_pids, nontrain = casf_eval()
    clean_set = {p for p in casf_pids if v2.get(p) not in ("train", "val")}
    losses = [l.strip() for l in args.losses.split(",") if l.strip()]

    feats = load_feats_basename(args.feat)
    present = [p for p in casf_pids if p in feats and p in pK]
    dim = next(iter(feats.values())).shape[0]
    print(f"encoder={args.label}  dim={dim}  feat={args.feat}", flush=True)
    print(f"CASF: {len(casf_pids)} leaky | {len(nontrain)} nontrain | {len(clean_set)} clean "
          f"| {len(present)}/{len(casf_pids)} CASF pids present in bundle | seeds={args.seeds}\n", flush=True)

    hdr = f"{'subset':9} | {'loss':9} | {'pearson r':>16} | {'spearman rho':>16} | {'RMSE':>14} | n"
    print(hdr)
    print("-" * len(hdr))
    for loss in losses:
        res = run_condition(args.label, feats, pK, v2, casf_pids, nontrain, clean_set,
                            build_loss(loss, args.aux_weight), args.seeds)
        for subset in ("leaky", "nontrain", "clean"):
            d = res[subset]
            print(f"{subset:9} | {loss:9} | "
                  f"{d['pearson']['mean']:.4f}±{d['pearson']['std']:.4f} | "
                  f"{d['spearman']['mean']:.4f}±{d['spearman']['std']:.4f} | "
                  f"{d['rmse']['mean']:.3f}±{d['rmse']['std']:.3f} | {d['n']}", flush=True)
        print()


if __name__ == "__main__":
    main()
