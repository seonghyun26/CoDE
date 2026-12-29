"""Python training lifecycle shared by all affinity model families."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from src.paths import NATIVE
from baselines import model_store  # noqa: E402
from baselines.adapters import BASELINES  # noqa: E402
from baselines.benchmark import load_split  # noqa: E402


@lru_cache(None)
def interpreter(name):
    local = Path.home() / ".conda/envs" / name / "bin/python"
    if local.is_file():
        return local
    paths = json.loads(subprocess.check_output([os.getenv("CONDA_EXE", "conda"), "env", "list", "--json"]))[
        "envs"
    ]
    for prefix in map(Path, paths):
        if prefix.name == name:
            return prefix / "bin/python"
    raise RuntimeError(f"Missing conda environment {name}. Pass --conda-envs.")


def add_worker_options(parser):
    group = parser.add_argument_group("worker options")
    group.add_argument("--conda-envs", type=Path)
    group.add_argument("--wandb-mode", choices=("disabled", "offline", "online"))
    group.add_argument("--bindnet-checkpoint", type=lambda value: Path(value).expanduser().absolute())
    for key in ("steps", "batch-size", "validate-every", "save-every", "patience"):
        group.add_argument("--bindnet-" + key, type=int)


class Trainer:
    """An isolated native environment with a shared split, seed and scoring protocol."""

    directory = None
    batched = False

    def __init__(self, family, seeds, gpu, dry=False, options=None):
        self.root = ROOT / (self.directory or family)
        self.runs = NATIVE / ("ipdiff" if family == "ipnet" else family)
        if not dry:
            (self.runs / "_edrscc").mkdir(parents=True, exist_ok=True)
        self.data = ROOT / "data" / family
        self.seeds = seeds
        self.dry = dry
        self.options = options or {}
        if dry or "conda_envs" in self.options:
            envs = self.options.get("conda_envs", Path.home() / ".conda/envs")
            self.python = envs / self.environment / "bin/python"
        else:
            self.python = interpreter(self.environment)
        self.env = dict(
            CUDA_VISIBLE_DEVICES=str(gpu),
            GPU=str(gpu),
            SEEDS=" ".join(map(str, seeds)),
            WANDB_MODE=self.options.get("wandb_mode", "offline"),
            PATH=f"{self.python.parent}:{os.environ['PATH']}",
        )

    def run(self, *args, cwd=None, env=None, log=None, executable=None):
        cwd = cwd or self.root
        argv = list(map(str, [executable or self.python, *args]))
        command = shlex.join(argv)
        print(f"[{cwd.name}] {command}", flush=True)
        if not self.dry:
            opts = dict(cwd=cwd, env={**os.environ, **self.env, **(env or {})}, check=True)
            if log:
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("w") as stream:
                    subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, **opts)
            else:
                subprocess.run(argv, **opts)
        return command

    def keep(self, seed, command, *files, **kwargs):
        if not self.dry:
            model_store.keep(self.name, self.split, seed, files, command, **kwargs)

    def prepare(self, splits):
        """Models reading raw inputs directly require no preparation."""

    def fit_predict(self, seeds):
        raise NotImplementedError

    def predict(self):
        raise NotImplementedError

    def execute(self, names, splits, stage):
        if stage == "featurize":
            self.prepare(splits)
            return
        for self.name in names:
            wrapper = BASELINES[self.name]
            self.variant = wrapper.variant or self.name
            if wrapper.mode == "zero_shot":
                self.predict()
                continue
            for self.split in splits:
                batches = [self.seeds] if self.batched else [(seed,) for seed in self.seeds]
                for seeds in batches:
                    print(f"Training {self.name} {self.split} seeds={seeds}", flush=True)
                    self.fit_predict(seeds)


def main():
    from baselines.trainers import TRAINERS

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["featurize", "train_eval", "predict"])
    parser.add_argument("--methods", required=True)
    parser.add_argument("--split", action="append", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    add_worker_options(parser)
    args = parser.parse_args()
    names = args.methods.split(",")
    families = {BASELINES[n].family for n in names}
    if len(families) != 1:
        parser.error("Select a single family per worker")
    family = families.pop()
    if args.stage == "predict" and any(BASELINES[n].mode != "zero_shot" for n in names):
        parser.error("predict is for zero-shot models")
    splits = [load_split(s).name for s in args.split]
    options = {k: v for k, v in vars(args).items() if v is not None and
               (k.startswith("bindnet_") or k in ("conda_envs", "wandb_mode"))}
    trainer = TRAINERS[family](family, tuple(args.seeds), args.gpu, args.dry_run, options=options)
    trainer.execute(names, splits, args.stage)


if __name__ == "__main__":
    main()
