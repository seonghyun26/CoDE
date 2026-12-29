#!/usr/bin/env python3
"""Run the external affinity baselines of Table 1 from one place.

    cd baselines
    python baseline.py --list                                   # baselines and their families
    python baseline.py --status                                 # what exps/task1/baselines/ holds
    python baseline.py --baselines get,profsa --dry-run         # print the exact commands
    python baseline.py --all                                    # every baseline: train_eval, 5 seeds
    python baseline.py --all --eval-only                        # rescore the predictions on disk
    python baseline.py --baselines cheapnet --stages featurize,train_eval --splits lp_edrscc_v2

Run from the repository root with python task1-affinity_regression/baselines/baseline.py.
Each family shares preparation and runs in an isolated worker with its native environment.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from baselines.training import add_worker_options  # noqa: E402
from baselines.adapters import BASELINES, GROUPS  # noqa: E402
from baselines.benchmark import V2, CL3, Split, check_count, expected, load_split, pid_set, test_sets  # noqa: E402


from src.validation import valid_metrics
from src.paths import BASELINE_RESULTS as RESULTS, REPO, TASK  # noqa: E402

STAGES = ("featurize", "train_eval")
DEFAULT_SPLITS = (V2, CL3)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_GPUS = (4, 5, 6, 7)


def families(names):
    """Serialize variants sharing preprocessing, checkpoints or trainer ports."""
    grouped = {}
    for name in names:
        grouped.setdefault(BASELINES[name].family, []).append(name)
    return list(grouped.values())


@dataclass(frozen=True)
class Experiment:
    splits: tuple[Split, ...]
    seeds: tuple[int, ...]
    stages: tuple[str, ...]
    eval_only: bool = False
    output: Path = RESULTS
    archive: Path | None = None
    worker_args: tuple[str, ...] = ()

    def commands(self, names, gpu):
        """One shared preprocessing pass, one native invocation, one scorer."""
        model = BASELINES[names[0]]
        if not self.eval_only:
            for stage in STAGES:
                if stage not in self.stages:
                    continue
                if stage == "train_eval" and model.mode == "zero_shot":
                    stage = "predict"
                argv = [
                    sys.executable,
                    str(HERE / "training.py"),
                    stage,
                    *self.worker_args,
                    "--methods",
                    ",".join(names),
                    "--gpu",
                    str(gpu),
                    "--seeds",
                    *map(str, model.seeds(self.seeds)),
                ]
                for split in self.splits:
                    argv.extend(["--split", split.name])
                yield stage, argv
        if self.eval_only or "train_eval" in self.stages:
            argv = [
                sys.executable,
                str(HERE / "evaluate.py"),
                "--methods",
                ",".join(names),
                "--splits",
                ",".join(s.name for s in self.splits),
                "--seeds",
                ",".join(map(str, self.seeds)),
                "--output-dir",
                str(self.output),
            ]
            if self.archive:
                argv.extend(["--archive", str(self.archive)])
            if not self.eval_only:
                argv.extend(["--native-only", "--require-complete"])
            yield "score", argv


def run_baseline(names, experiment, gpu, log_dir, dry_run):
    name = ",".join(names)
    log_path = log_dir / f"{BASELINES[names[0]].family}.log"
    started = time.monotonic()
    with open(os.devnull if dry_run else log_path, "a") as log:
        for stage, argv in experiment.commands(names, gpu):
            shown = shlex.join(argv)
            print(f"[{name}/{stage}] $ {shown}", flush=True)
            if dry_run:
                if stage != "score":
                    subprocess.run([*argv, "--dry-run"], check=True)
                continue
            print(f"\n=== {datetime.now():%F %T} {stage}\n$ {shown}", file=log, flush=True)
            if stage == "score":
                result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                log.write(result.stdout)
                for line in result.stdout.splitlines():
                    if any(msg in line for msg in ("missing scores:", "missing predictions", "no predictions found")):
                        print(line, flush=True)
                rc = result.returncode
            else:
                rc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                return name, "failed", f"{stage} rc={rc}", log_path
    return name, "ok", f"{(time.monotonic() - started) / 60:.1f} min", log_path


def complete(name, splits, seeds, output):
    path = output / f"{name}.csv"
    if not path.exists():
        return False
    try:
        required = expected(BASELINES[name], splits, seeds)
        sizes = {(split, cohort): len(pid_set(filename, split))
                 for split in splits for sets in test_sets(split).values() for cohort, filename in sets}
        with path.open(newline="") as fh:
            have = set()
            for row in csv.DictReader(fh):
                if row["method"] != name:
                    continue
                key = (row["split"], row["test_set"], int(row["seed"]))
                if key not in required:
                    continue
                check_count(name, *key[:2], int(row["n"]), sizes[key[:2]])
                if key in have or not valid_metrics(row, sign_free=BASELINES[name].sign_free):
                    return False
                have.add(key)
    except (OSError, ValueError, TypeError, KeyError, csv.Error):
        return False
    return have == required


def shown_path(path: Path) -> str:
    """A path relative to the repo when it is inside it."""
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def cmd_list() -> None:
    print(f"{'baseline':<16}{'mode':<14}{'family':<30}what it is")
    print("-" * 122)
    for name, bl in BASELINES.items():
        family = bl.family + (f" / {bl.variant}" if bl.variant else "")
        print(f"{name:<16}{bl.mode:<14}{family:<30}{bl.label}")


def cmd_status(splits: list, output) -> None:
    """Seeds and mean Spearman rho per split's main test set, from exps/task1/baselines/<method>.csv."""
    print(f"{'baseline':<16}" + "".join(f"{s:<26}" for s in splits))
    print("-" * (16 + 26 * len(splits)))
    for name in BASELINES:
        path = output / f"{name}.csv"
        rows = []
        if path.exists():
            with path.open() as fh:
                rows = list(csv.DictReader(fh))
        cells = ""
        for split in splits:
            test = test_sets(split)["test"][0][0]
            rho = [float(r["spearman"]) for r in rows if r["split"] == split and r["test_set"] == test]
            cells += f"{f'{test} rho {sum(rho) / len(rho):.3f} ({len(rho)} seeds)' if rho else '-':<26}"
        print(f"{name:<16}{cells}")
    print("\nRescore what is on disk: python task1-affinity_regression/baselines/baseline.py --all --eval-only")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baselines", default="", help=f"comma-separated names, or a group: {', '.join(GROUPS)}")
    ap.add_argument("--all", action="store_true", help="same as --baselines all")
    ap.add_argument("--splits", default=",".join(DEFAULT_SPLITS))
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument(
        "--gpus", default=",".join(map(str, DEFAULT_GPUS)), help="GPU pool; one model family per GPU"
    )
    ap.add_argument("--stages", default="train_eval", help=f"subset of {', '.join(STAGES)}")
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="train_eval without training: rescore the predictions on disk",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip a baseline whose results CSV has all requested cohorts and seeds",
    )
    ap.add_argument(
        "--output-dir", type=Path, default=RESULTS, help="score CSV and normalized prediction directory"
    )
    ap.add_argument("--archive", type=Path, help="rescore an existing results directory with --eval-only")
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--status", action="store_true")
    add_worker_options(ap)
    args = ap.parse_args()
    worker_args = []
    for key, value in vars(args).items():
        if value is None or not (key.startswith("bindnet_") or key in ("conda_envs", "wandb_mode")):
            continue
        if isinstance(value, int) and value < 1:
            ap.error(f"{key} must be positive")
        worker_args.extend(["--" + key.replace("_", "-"), str(value)])

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if args.list:
        cmd_list()
        return 0
    if args.status:
        cmd_status(splits, args.output_dir)
        return 0

    picked = args.baselines.strip() or ("all" if args.all else "")
    if not picked:
        ap.error("pass --baselines <names|group> or --all (see --list)")
    names = GROUPS.get(picked) or [n.strip() for n in picked.split(",") if n.strip()]
    unknown = [n for n in names if n not in BASELINES]
    if unknown:
        ap.error(f"unknown baseline(s) {unknown}; see --list")
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    bad = [s for s in stages if s not in STAGES]
    if bad:
        ap.error(f"unknown stage(s) {bad}; choose from {STAGES}")

    if args.archive and not args.eval_only:
        ap.error("--archive requires --eval-only")
    if not all((names, splits, seeds, gpus, stages)) or min(seeds + tuple(gpus)) < 0:
        ap.error("provide models, splits, stages, and non-negative seeds and GPUs")
    if any(len(set(values)) != len(values) for values in (names, splits, seeds, gpus)):
        ap.error("duplicate models, splits, seeds or GPUs")
    try:
        datasets = tuple(load_split(split) for split in splits)
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))
    if args.skip_existing and (args.eval_only or "train_eval" in stages):
        done = [n for n in names if complete(n, splits, seeds, args.output_dir)]
        for n in done:
            print(f"[skip] {n}: {shown_path(args.output_dir / f'{n}.csv')} has {', '.join(splits)}")
        names = [n for n in names if n not in done]
    if not names:
        print("nothing to run.")
        return 0

    log_dir = (
        Path(args.log_dir)
        if args.log_dir
        else REPO / "exps/task1/log" / "baselines" / datetime.now().strftime("%y%m%d_%H%M%S")
    )
    print(
        f"{len(names)} baseline(s), stages={list(stages)}, splits={splits}, seeds={list(seeds)}, gpus={gpus}"
    )
    experiment = Experiment(
        datasets, seeds, stages, eval_only=args.eval_only, output=args.output_dir,
        archive=args.archive, worker_args=tuple(worker_args),
    )
    queue = families(names)
    if args.dry_run:
        for i, name in enumerate(queue):
            run_baseline(name, experiment, gpus[i % len(gpus)], log_dir, True)
        print("\n[dry-run] nothing executed.")
        return 0
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"logs: {shown_path(log_dir)}\n")

    free = list(gpus)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        pending = {}
        while queue or pending:
            while queue and free:
                name, gpu = queue.pop(0), free.pop(0)
                fut = pool.submit(run_baseline, name, experiment, gpu, log_dir, False)
                pending[fut] = gpu
            finished, _ = concurrent.futures.wait(pending, return_when="FIRST_COMPLETED")
            for fut in finished:
                free.append(pending.pop(fut))
                results.append(fut.result())
                name, state, detail, _ = results[-1]
                print(f"[{state}] {name} {detail}", flush=True)

    failed = [r for r in results if r[1] != "ok"]
    for name, _, detail, log_path in failed:
        print(f"FAILED {name}: {detail} (log: {shown_path(log_path)})")
    print(f"\nScores: {shown_path(args.output_dir)}/<method>.csv.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
