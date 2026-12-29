"""Launch generator training and sampling from the voxbind environment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "task2-ligand_generation"
CROPS = ROOT / "dataset/data/pretrain/xray_crops_aligned_v5"
BASE = "voxbind_base"
FUSION = "voxbind_density_fusion"


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def devices(value):
    ids = value.split(",")
    if not all(i.isdecimal() for i in ids) or len(set(map(int, ids))) != len(ids):
        raise argparse.ArgumentTypeError("expected distinct GPU ids, e.g. 0,1")
    return ids


def launch(script, gpus, options, dry_run):
    cmd = [sys.executable]
    if script == "train_ddp.py" and not dry_run:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={len(gpus)}"]
    cmd += [script, *options]
    if dry_run:
        cmd += ["--cfg", "job"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus), TORCHDYNAMO_DISABLE="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    subprocess.run(cmd, cwd=TASK, env=env, check=True)


def fusion_options(args, warm):
    crops = args.crops.resolve()
    encoder = args.encoder.resolve()
    if not args.dry_run:
        if not encoder.is_file() or not encoder.stat().st_size:
            raise ValueError(f"Missing or empty encoder: {encoder}")
        if args.mode != "all" and (not warm.is_file() or not warm.stat().st_size):
            raise ValueError(f"Missing or empty warm start: {warm}")
        if not (crops / "train").is_dir():
            raise FileNotFoundError(crops / "train")
    cfg = yaml.safe_load(encoder.with_name("cfg.yaml").read_text())
    model = cfg.get("model", cfg)
    geometry = {k: model[k] for k in ("dim", "depth", "heads", "mlp_ratio", "dropout",
                                      "n_in_channels", "channel_groups") if k in model}
    geometry["patch"] = model.get("patch_size", 8)
    count = args.subset
    if count is None and not (crops / "train_available.npy").exists() and args.dry_run:
        raise ValueError("provide --subset for a dry run without the availability mask")
    if not args.dry_run or count is None:
        mask = np.load(crops / "train_available.npy")
        if mask.ndim != 1 or mask.dtype != np.bool_:
            raise ValueError("Invalid training availability mask")
        available = int(mask.sum()) - args.validation
        if count is None:
            count = available
        elif count > available:
            raise ValueError("Training and validation exceed available crops")
    if count < 1:
        raise ValueError("no training examples after validation split")
    return [
        "+experiment=voxbind_fusion_champion_reference", "+prefetch_factor=8",
        f"pretrained_path={warm}", f"dset.crops_dir={crops}", f"dset.subset_n={count}",
        f"dset.subset_val_n={args.validation}", f"model.density_pretrained_path={encoder}",
        f"model.fusion={args.fusion}", f"++model.density_cond_dropout={args.cond_dropout}",
        *(f"model.density_vit.{k}={json.dumps(v)}" for k, v in geometry.items()),
    ]


def preset(args):
    options = [f"+experiment={args.experiment}", *args.overrides]
    launch("train_ddp.py", args.gpus, options, args.dry_run)


def warm_start(args):
    if args.warm_start:
        return args.warm_start.resolve()
    checkpoint = ROOT / "exps/task2" / BASE / "checkpoint.pth.tar"
    if args.mode == "all" or checkpoint.is_file():
        return checkpoint
    archived = ROOT / "exps/task2/gen_voxbind_base_ep350/checkpoint.pth.tar"
    if archived.is_file():
        return archived
    return ROOT / "model/voxbind_sig0.9_crossdocked/checkpoint.pth.tar"


def train(args):
    if args.mode == "all" and (args.name or args.warm_start):
        raise ValueError("use separate base and fusion runs for custom names or warm starts")
    modes = ("base", "fusion") if args.mode == "all" else (args.mode,)
    runs = [(mode, args.name or (BASE if mode == "base" else FUSION)) for mode in modes]
    if not args.dry_run:
        for _, name in runs:
            folder = ROOT / "exps/task2" / name
            if (folder / "cfg.yaml").exists() or any(folder.glob("checkpoint*.pth.tar")):
                raise ValueError(f"Existing run: {folder}. Resume it or use a new name. "
                                 "To reuse a completed base, run --mode fusion.")
    fusion = fusion_options(args, warm_start(args)) if "fusion" in modes else None
    for mode, name in runs:
        base = mode == "base"
        if base:
            options = ["ddp_static_graph=true", "wjs.n_targets=0"]
        else:
            options = fusion
        options += [f"exp_name={name}", f"num_epochs={args.epochs or (350 if base else 100)}",
                    f"bsz={args.batch_size}", f"smooth_sigma={args.sigma}", f"wandb={args.wandb}",
                    f"num_workers={args.workers if args.workers is not None else (8 if base else 12)}",
                    f"lr={args.lr}", f"wd={args.wd}"]
        launch("train_ddp.py", args.gpus, options, args.dry_run)


def chunks(gpus, pockets):
    size, extra = divmod(pockets, len(gpus))
    start = 0
    for i, gpu in enumerate(gpus):
        stop = start + size + (i < extra)
        if stop > start:
            yield gpu, start, stop - 1
        start = stop


def sample(args):
    folder = args.checkpoint.resolve()
    if not (folder / "checkpoint.pth.tar").is_file():
        raise FileNotFoundError(folder / "checkpoint.pth.tar")
    model = yaml.safe_load((folder / "cfg.yaml").read_text())["model"]
    dest = folder / "samples" / args.out
    options = [f"pretrained_path={folder}", f"save_dir={dest}", f"out_dir={args.out}",
               f"wjs.split={args.split}", f"wjs.n_samples_per_pocket={args.samples}",
               f"wjs.n_targets={args.pockets}", "hydra.job.chdir=false"]
    if model.get("with_density"):
        crops = args.crops.resolve()
        if not args.dry_run and not (crops / args.split).is_dir():
            raise FileNotFoundError(crops / args.split)
        options += ["dset=crossdocked_xray", f"dset.crops_dir={crops}"]

    if not args.dry_run:
        try:
            dest.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise ValueError(f"Sampling output already exists: {dest}. Choose another --out name.") from None

    def worker(chunk):
        gpu, start, end = chunk
        launch("sample.py", [gpu], options + [f"wjs.start={start}", f"wjs.end={end}",
               f"hydra.run.dir={dest}/_run_gpu{gpu}"], args.dry_run)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(worker, chunks(args.gpus, args.pockets)))
    if not args.dry_run and not any(dest.glob("target_*/samples.sdf")):
        raise ValueError(f"No pockets produced samples in {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    t = commands.add_parser("train")
    s = commands.add_parser("sample")
    recipe = commands.add_parser("preset")
    recipe.set_defaults(run=preset)
    recipe.add_argument("experiment", choices=sorted(p.stem for p in (TASK / "configs/experiment").glob("*.yaml")))
    recipe.add_argument("overrides", nargs="*")
    for cmd in (t, s, recipe):
        cmd.add_argument("--gpus", type=devices, default="0")
        if cmd is not recipe:
            cmd.add_argument("--crops", type=Path, default=CROPS)
        cmd.add_argument("--dry-run", action="store_true", help="compose Hydra configs without launching GPU jobs")
    t.set_defaults(run=train)
    t.add_argument("--mode", choices=["base", "fusion", "all"], default="fusion")
    t.add_argument("--name")
    t.add_argument("--encoder", type=Path, default=ROOT / "model/CDG_v2/checkpoint_e0025.pth.tar")
    t.add_argument("--warm-start", type=Path)
    t.add_argument("--fusion", choices=("token_concat", "proj_sum", "proj_pocket"), default="token_concat")
    t.add_argument("--epochs", type=positive)
    t.add_argument("--workers", type=int)
    t.add_argument("--batch-size", type=positive, default=8)
    t.add_argument("--sigma", type=float, default=0.9)
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--wd", type=float, default=1e-2)
    t.add_argument("--cond-dropout", type=float, default=0)
    t.add_argument("--subset", type=positive)
    t.add_argument("--validation", type=positive, default=100)
    t.add_argument("--wandb", action="store_true")
    s.set_defaults(run=sample)
    s.add_argument("checkpoint", type=Path)
    s.add_argument("--out", default="samples_test100")
    s.add_argument("--samples", type=positive, default=10)
    s.add_argument("--pockets", type=positive, default=100)
    s.add_argument("--split", default="test")
    args = parser.parse_args()
    try:
        args.run(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
