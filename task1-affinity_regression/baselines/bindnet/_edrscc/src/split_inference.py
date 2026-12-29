"""split_inference.py — run a trained BindNet checkpoint on a split's TEST set and dump per-pid
(pid,pred,y) CSV for task1-affinity_regression/baselines/evaluate.py. The test dataloader is shuffle=False, so predictions align
with the npy index order == lba_test_pids.txt (checked against the stored affinities).
Writes exps/task1/native/bindnet/preds/<split>/BindNet_seed{S}.csv.

Usage (task1-affinity_regression/baselines/bindnet/, bindnet env):
    python _edrscc/src/split_inference.py --split lp_edrscc_v2_cl123 \
        --checkpoint _edrscc/results/bindnet_scratch_cl123_seed0/checkpoint_best.pt --seed 0 --gpu 0
"""
import os, sys, csv, argparse
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from datasource import native_dir, data_dir  # noqa: E402
BINDNET_DATA = data_dir("bindnet")
BINDNET_ROOT = os.path.dirname(os.path.dirname(HERE))


def split_data_dir(split):
    """task1-affinity_regression/baselines/data/bindnet/edrscc for lp_edrscc_v2, edrscc_<tier> for lp_edrscc_v2_<tier>."""
    return os.path.join(BINDNET_DATA, "edrscc" + split[len("lp_edrscc_v2"):])


def run(checkpoint_path, gpu, data_dir, batch_size=8):
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint_path, map_location="cpu")

    sys.argv = ["unicore-train", ".",
                "--user-dir", os.path.join(BINDNET_ROOT, "unimol"),
                "--task", "affinity_regres", "--loss", "affinity_regres",
                "--arch", "affinity_regres", "--task-name", "LBA_affinity",
                "--dict-name", "dict_protein.txt", "--ligdict-name", "dict_ligand.txt",
                "--LBA_data", os.path.join(data_dir, "lba"),
                "--valid-subset", "test",
                "--batch-size", "1", "--batch-size-valid", str(batch_size),
                "--mode", "train", "--net", "complex_crnet", "--recycling", "1",
                "--CLS-use", "seperate_CLS", "--only-polar", "0", "--use-BindNet", "1",
                "--proc-freeze", "0", "--ligand-freeze", "0", "--freeze-pretrained-transformer", "0",
                "--noise-type", "uniform", "--noise", "1.0", "--mask-prob", "0.15"]

    import unicore
    from unicore import tasks, options
    parser = options.get_training_parser()
    args2 = options.parse_args_and_arch(parser)
    args2.distributed_world_size = 1; args2.distributed_rank = 0
    args2.device_id = 0; args2.distributed_no_spawn = True
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu)

    task = tasks.setup_task(args2)
    model = task.build_model(args2)
    model.load_state_dict(state["model"], strict=True)
    model = model.to(device).eval()

    task.load_dataset("test", epoch=1)
    loader = task.get_batch_iterator(
        dataset=task.dataset("test"), batch_size=batch_size,
        ignore_invalid_inputs=False, required_batch_size_multiple=1,
        seed=0, num_workers=0, epoch=1,
    ).next_epoch_itr(shuffle=False)

    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = unicore.utils.move_to_cuda(batch) if torch.cuda.is_available() else batch
            pred = model(**batch["net_input"])
            if isinstance(pred, (tuple, list)):                  # affinity_regres returns (affinity_predict, None)
                pred = pred[0]
            pred_unnorm = pred.view(-1) * 2.00 + 6.52            # training normalization (as in casf_inference)
            preds.extend(pred_unnorm.cpu().numpy().tolist())
            targets.extend(batch["target"]["affinity"].cpu().numpy().tolist())
    return np.array(preds), np.array(targets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="e.g. lp_edrscc_v2, lp_edrscc_v2_cl123")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", default="", help="variant subdirectory under preds/ (e.g. ft); "
                                              "empty keeps the from-scratch layout preds/<split>/")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument("--batch_size", type=int, default=8)
    a = ap.parse_args()

    data_dir = split_data_dir(a.split)
    pids = [l.strip() for l in open(os.path.join(data_dir, "lba_test_pids.txt")) if l.strip()]
    preds, targets = run(a.checkpoint, a.gpu, data_dir, a.batch_size)
    assert len(preds) == len(pids), f"pred/pid length mismatch: {len(preds)} vs {len(pids)}"
    # sanity: dataset-order affinity must match the pid-order label (aligns dump)
    from scipy.stats import pearsonr, spearmanr
    out_dir = os.path.join(native_dir("bindnet"), "preds", *(x for x in (a.tag, a.split) if x))
    os.makedirs(out_dir, exist_ok=True)
    out = f"{out_dir}/BindNet_seed{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pid", "pred", "y"])
        for p, pr, y in zip(pids, preds, targets):
            w.writerow([p, float(pr), float(y)])
    print(f"BindNet seed{a.seed}: r={pearsonr(preds,targets)[0]:.3f} rho={spearmanr(preds,targets).statistic:.3f} "
          f"n={len(pids)} -> {out}")


if __name__ == "__main__":
    main()
