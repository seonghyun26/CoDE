"""casf_inference.py — Run BindNet inference on CASF-2016 npy files using a saved checkpoint.

This script uses unicore's task/model infrastructure to load the checkpoint,
run inference on CASF, and compute leaky / nontrain metrics.

Usage (from task1-affinity_regression/baselines/bindnet/ dir, bindnet env):
    python _edrscc/src/casf_inference.py \
        --checkpoint _edrscc/results/bindnet_casf_seed0/checkpoint_best.pt \
        --gpu 6

Output: JSON with per-sample predictions, printed at end.
"""
import os
import sys
import csv
import json
import argparse
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "10988")
import numpy as np
import torch

# Set up paths
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from datasource import CASF_RESULTS, data_dir  # noqa: E402
BINDNET_DATA = data_dir("bindnet")
BINDNET_ROOT = os.path.dirname(os.path.dirname(HERE))
DATA_DIR = os.path.join(BINDNET_DATA, "edrscc")
META_FILE = os.path.join(BINDNET_DATA, "casf", "lba_casf_meta.npy")


def compute_metrics(preds, targets):
    from scipy.stats import pearsonr, spearmanr
    r, _ = pearsonr(preds, targets)
    rho, _ = spearmanr(preds, targets)
    rmse = np.sqrt(np.mean((np.array(preds) - np.array(targets))**2))
    return r, rho, rmse


def run_casf_inference(checkpoint_path, gpu=6, batch_size=8):
    """Load checkpoint and run inference on CASF npy splits."""
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    state = torch.load(checkpoint_path, map_location="cpu")
    # Load the casf npy data directly
    casf_npy = os.path.join(DATA_DIR, "lba_casf_test.npy")
    if not os.path.exists(casf_npy):
        casf_npy = os.path.join(DATA_DIR, "lba_casf.npy")
    casf_data = np.load(casf_npy, allow_pickle=True).item()

    meta = np.load(META_FILE, allow_pickle=True)  # (pid, in_v2train)
    n = len(casf_data['index'])
    assert len(meta) == n, f"Meta length mismatch: {len(meta)} != {n}"

    pids = [str(m[0]).lower() for m in meta]
    in_v2train = np.array([int(m[1]) for m in meta])

    # We need to use the unicore task/model setup to properly run inference
    # Set up environment
    sys.argv = ["unicore-train", ".",
                "--user-dir", os.path.join(BINDNET_ROOT, "unimol"),
                "--task", "affinity_regres", "--loss", "affinity_regres",
                "--arch", "affinity_regres",
                "--task-name", "LBA_affinity",
                "--dict-name", "dict_protein.txt",
                "--ligdict-name", "dict_ligand.txt",
                "--LBA_data", os.path.join(DATA_DIR, "lba"),
                "--valid-subset", "casf_test,casf_leaky_test,casf_nontrain_test",
                "--batch-size", "1",
                "--batch-size-valid", str(batch_size),
                "--mode", "train",
                "--net", "complex_crnet",
                "--recycling", "1",
                "--CLS-use", "seperate_CLS",
                "--only-polar", "0",
                "--use-BindNet", "1",
                "--noise-type", "uniform",
                "--noise", "1.0",
                "--mask-prob", "0.15",
                ]

    import unicore
    from unicore import tasks, options

    parser = options.get_training_parser()
    args2 = options.parse_args_and_arch(parser)
    args2.distributed_world_size = 1
    args2.distributed_rank = 0
    args2.device_id = 0
    args2.distributed_no_spawn = True

    # Force GPU to our target
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu)

    task = tasks.setup_task(args2)
    model = task.build_model(args2)

    # Load weights
    model.load_state_dict(state["model"], strict=True)
    model = model.to(device)
    model.eval()

    # Load casf dataset
    task.load_dataset("casf_test", epoch=1)
    casf_loader = task.get_batch_iterator(
        dataset=task.dataset("casf_test"),
        batch_size=batch_size,
        ignore_invalid_inputs=False,
        required_batch_size_multiple=1,
        seed=0,
        num_workers=0,
        epoch=1,
    ).next_epoch_itr(shuffle=False)

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in casf_loader:
            batch = unicore.utils.move_to_cuda(batch)
            pred = model(**batch['net_input'], features_only=True,
                         classification_head_name=getattr(args2, "classification_head_name", None))[0]
            # Unnormalize
            mean = 6.52
            std = 2.00
            pred_unnorm = pred.view(-1) * std + mean
            all_preds.extend(pred_unnorm.cpu().numpy().tolist())
            all_targets.extend(batch['target']['affinity'].cpu().numpy().tolist())

    return np.array(all_preds), np.array(all_targets), in_v2train, pids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=None, help="optional per-PID CSV output")
    args = ap.parse_args()

    preds, targets, in_v2train, pids = run_casf_inference(
        args.checkpoint, args.gpu, args.batch_size)
    assert len(preds) == len(pids), f"{len(preds)} predictions vs {len(pids)} PIDs"

    output = args.output or os.path.join(CASF_RESULTS, f"BindNet_casf2016_preds_seed{args.seed}.csv")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pid", "pred", "y"])
        writer.writerows((pid, float(pred), float(y))
                         for pid, pred, y in zip(pids, preds, targets))

    # Compute metrics
    r_leaky, rho_leaky, rmse_leaky = compute_metrics(preds, targets)

    mask_nt = (in_v2train == 0)
    r_nt, rho_nt, rmse_nt = compute_metrics(preds[mask_nt], targets[mask_nt])

    result = {
        "leaky": {"pearson": float(r_leaky), "spearman": float(rho_leaky), "rmse": float(rmse_leaky), "n": int(len(preds))},
        "nontrain": {"pearson": float(r_nt), "spearman": float(rho_nt), "rmse": float(rmse_nt), "n": int(mask_nt.sum())},
        "checkpoint": args.checkpoint,
        "predictions": output,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
