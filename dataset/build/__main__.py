"""Prepare the datasets for pretraining and downstream experiments."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from . import downstream, plinder
from .registry import DATASET_DIR, DATASETS, PIPELINES, Step

ROOT = DATASET_DIR.parent


def run(task, stage, dry_run):
    folder = DATASET_DIR / DATASETS[task]
    env = os.environ.copy()
    for key, path in (("PYTHONPATH", ROOT), ("LD_LIBRARY_PATH", Path(sys.executable).resolve().parents[1] / "lib")):
        env[key] = os.pathsep.join(filter(None, (str(path), env.get(key))))

    if task == "task2" and stage in ("download", "all"):
        from .crossdocked import prepare_receptors

        print("[task2/download] check full receptors in dataset/data/crossdocked/test_set", flush=True)
        if not dry_run:
            prepare_receptors(ROOT / "dataset/data")

    checked = set()

    def ready(step):
        if task == "pretrain" and not dry_run:
            if step not in checked:
                if not plinder.reusable(ROOT, step):
                    return False
                checked.add(step)
            return True
        return downstream.complete(ROOT, step)

    if stage == "all" and all(ready(step) for step in PIPELINES[task]["process"]):
        if task == "task2" and not dry_run:
            subprocess.run([sys.executable, str(folder / "preprocess_crossdocked.py"), "--verify-only"],
                           cwd=ROOT, env=env, check=True)
        for step in PIPELINES[task]["process"]:
            print(f"[{task}/process] reuse {step.script} {shlex.join(step.args)}")
        return

    for name, steps in PIPELINES[task].items():
        if stage not in ("all", name):
            continue
        if task == "task2" and stage == "process":
            steps = (Step("preprocess_crossdocked.py", ("--verify-only",)), *steps)
        for step in steps:
            script = folder / step.script
            if not script.is_file():
                raise FileNotFoundError(script)
            check_plinder = task == "pretrain" and name == "process"
            reuse = ready(step) if name == "process" else step.complete(ROOT)
            args = [str(script.relative_to(ROOT)), *step.args]
            if check_plinder and not reuse:
                args.extend(plinder.recovery_args(ROOT, step))
            print(f"[{task}/{name}] {'reuse' if reuse else 'python'} {shlex.join(args)}", flush=True)
            if not dry_run and not reuse:
                if step.script == "00b_density_preprocess.py" and downstream.pending_downloads(ROOT / "dataset/data"):
                    raise ValueError("Incomplete CrossDocked inputs. Rerun python -m dataset.build task2 --stage download")
                subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)
                if task == "task1" and name == "process" and not downstream.complete(ROOT, step):
                    raise ValueError(f"Incomplete PDBbind outputs for {step.args}")
                if check_plinder:
                    plinder.validate(ROOT, step.script)
                if step.script == "00b_density_preprocess.py" and not downstream.complete(ROOT, step):
                    raise ValueError("Incomplete or invalid CrossDocked density crops")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", metavar="TASK", help="all (default), pretrain, task1, task2")
    parser.add_argument("--stage", choices=["all", "download", "process"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tasks = args.tasks or ["all"]
    if tasks == ["all"]:
        tasks = list(DATASETS)
    if len(tasks) != len(set(tasks)) or any(t not in DATASETS for t in tasks):
        parser.error("choose all or distinct names from pretrain, task1, task2")
    for task in tasks:
        run(task, args.stage, args.dry_run)


if __name__ == "__main__":
    main()
