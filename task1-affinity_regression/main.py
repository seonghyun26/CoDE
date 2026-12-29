#!/usr/bin/env python3
"""Pretrain an encoder, extract its frozen features, and score a probe head on the affinity test sets.

    python task1-affinity_regression/main.py model=ab7v2p1_clean                  # data=lp_pdbbind
    python task1-affinity_regression/main.py model=ab7v2p1_clean data=sixset --stages features,evaluate
    python task1-affinity_regression/main.py model=ab7v2p1_clean 'data.splits=[lp_edrscc_v2_cl123]' data.seeds=3
    python task1-affinity_regression/main.py model=ab7v2p1_clean --dry-run        # print what would run

One encoder (configs/model/<model>.yaml) on one data protocol (configs/data/<data>.yaml), composed by
Hydra; any key can be overridden as key=value. Stages, each skipped when its output is already there
(--force redoes features and evaluate):
  pretrain   pretrain/scripts/pretrain.sh with model.pretrain; a run folder without checkpoint_final.json
             is resumed
  features   src.features of the chosen checkpoint, one cache per readout and layer
  evaluate   per readout, the layer with the best val ρ on data.select_split, then a head per split and
             seed scored on each split's test sets (src/evaluate.py); per-seed rows in
             <out_dir>/<data>.csv, mean ± std in <out_dir>/<data>.json

Run it in the voxbind environment; the config keys are described in configs/README.md.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from src import config as C
from src.cache import digest, feature_filename, pid_digest
from src.validation import valid_metrics
from src.paths import FEATURES, LP_CSV, REPO, SPLITS, TASK

sys.path.insert(0, str(REPO))

STAGES = ("pretrain", "features", "evaluate")


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def die(msg: str) -> None:
    log(f"error: {msg}")
    sys.exit(1)


def shown(path: Path) -> str:
    """A path relative to the repository when it is inside it."""
    path = Path(path)
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def run(cmd: list, dry: bool, env: dict | None = None, cwd: Path = REPO, logfile: Path | None = None) -> int:
    shown = " ".join(shlex.quote(str(c)) for c in cmd) + (f" > {logfile}" if logfile else "")
    log(("would run: " if dry else "run: ") + shown)
    if dry:
        return 0
    env = {**os.environ, **(env or {})}
    if logfile is None:
        return subprocess.run([str(c) for c in cmd], cwd=cwd, env=env).returncode
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with open(logfile, "a") as fh:
        return subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def training_now(name: str) -> bool:
    """A process on this machine is training this run (pretrain.sh passes exp_name=<name>)."""
    try:
        return subprocess.run(["pgrep", "-f", f"exp_name={name}( |$)"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def pretrain_complete(run_dir, overrides):
    marker = run_dir / "checkpoint_final.json"
    if not marker.exists():
        return False
    import torch
    from src.encoder import checkpoint_path
    try:
        record = json.loads(marker.read_text())
        epoch = int(record["epoch"])
        if epoch < 0 or not (run_dir / "cfg.yaml").is_file():
            raise ValueError("invalid epoch or missing cfg.yaml")
        weights = checkpoint_path(run_dir, epoch)
        final = run_dir / "checkpoint_final.pth.tar"
        if not weights.samefile(final) and digest(weights) != digest(final):
            raise ValueError("final and selected weights differ")
        state = torch.load(final, weights_only=False, map_location="meta")
        if state["epoch"] != epoch or not state["encoder_state_dict_ema"]:
            raise ValueError("invalid final encoder")
        for option in reversed(overrides):
            if str(option).startswith("num_epochs="):
                last = record.get("last_epoch")
                if last is None:
                    last = torch.load(run_dir / "checkpoint.pth.tar", weights_only=False, map_location="meta")["epoch"]
                return int(last) + 1 >= int(option.split("=", 1)[1])
        return True
    except Exception as exc:
        die(f"pretrain: invalid final checkpoint in {run_dir}: {exc}")


def stage_pretrain(cfg: dict, dry: bool) -> None:
    model = cfg["model"]
    pre, name, run_dir = model["pretrain"], model["name"], model["run_dir"]
    if not pre:
        log(f"pretrain: not in the config; evaluating {run_dir}")
        return
    if pretrain_complete(run_dir, pre["overrides"]):
        log(f"pretrain: {name} is finished (checkpoint_final.json)")
        return
    if training_now(name):
        msg = f"pretrain: {name} is being trained by another process; run the later stages when it ends"
        if not dry:
            die(msg)
        log(msg)
        return
    cmd = ["bash", REPO / "pretrain/scripts/pretrain.sh", "--experiment", pre["experiment"],
           "--name", name, "--gpus", str(pre["gpus"])]
    torchrun = Path(sys.executable).parent / "torchrun"
    if torchrun.is_file():
        cmd += ["--torchrun", str(torchrun)]
    overrides = [str(o) for o in pre["overrides"]]
    if (run_dir / "checkpoint.pth.tar").exists():
        log(f"pretrain: resuming {name} from its last checkpoint")
        overrides.append(f"resume={run_dir}")
    elif (run_dir / "checkpoint_final.json").exists():
        die(f"pretrain: cannot extend {run_dir} without checkpoint.pth.tar")
    if overrides:
        cmd += ["--", *overrides]
    if run(cmd, dry) != 0:
        die(f"pretraining failed; see exps/pretrain/log/{name}.log")
    if not dry and not pretrain_complete(run_dir, overrides):
        die(f"pretraining ended without {run_dir}/checkpoint_final.json; see exps/pretrain/log/{name}.log")


def resolve_epoch(model: dict, dry: bool = False):
    """model.epoch, with best read from the trainer's record (final, else best so far)."""
    if str(model["epoch"]) != "best":
        return int(model["epoch"])
    for record in ("checkpoint_final.json", "checkpoint_best.json"):
        path = model["run_dir"] / record
        if path.exists():
            return int(json.loads(path.read_text())["epoch"])
    if dry:
        return "best"
    die(f"epoch best: {model['run_dir']} has no checkpoint_best.json yet; set model.epoch")


def readout_layers(ro: dict) -> list:
    if ro.get("layers"):
        return [int(x) for x in ro["layers"]]
    return [int(ro.get("layer", 0))]


def cache_path(model: dict, epoch: int, pool: str, layer: int) -> Path:
    """src.features' output name for this run, checkpoint and readout."""
    return FEATURES / feature_filename(model["condition"], epoch, "v5", model["name"], pool, layer)


def feature_args(model, epoch, pool, layer):
    args = ["--condition", model["condition"], "--epoch", str(epoch), "--exp_dir", str(model["run_dir"]),
            "--tag", model["name"], "--pool", pool, "--layer", str(layer)]
    return args + list(map(str, model["features_args"]))


def requested_inputs(model, epoch, pool, layer):
    from src.features import VOXELS, build_parser, run_features
    args = build_parser().parse_args(feature_args(model, epoch, pool, layer))
    args.voxel_version = VOXELS
    return run_features(args, inputs_only=True)


def reusable(path, model, epoch, pool, layer):
    import pickle
    import torch
    try:
        meta = torch.load(path, map_location="meta", weights_only=False)
        inputs = requested_inputs(model, epoch, pool, layer)
        return (isinstance(meta, dict) and isinstance(meta.get("features"), dict)
                and meta.get("inputs") == inputs and pid_digest(meta["features"]) == inputs["pid_digest"])
    except (OSError, ValueError, EOFError, RuntimeError, pickle.UnpicklingError):
        return False


def stage_features(cfg: dict, dry: bool, force: bool) -> None:
    model = cfg["model"]
    name = model["name"]
    if not dry and not model["run_dir"].is_dir():
        die(f"features: no run folder {model['run_dir']}")
    epoch = resolve_epoch(model, dry)
    env = {"CUDA_VISIBLE_DEVICES": str(cfg["gpu"]),
           "PYTHONPATH": os.pathsep.join(filter(None, [str(TASK), os.environ.get("PYTHONPATH")]))}
    for ro in model["readouts"]:
        pool = ro.get("pool", "mean")
        for layer in readout_layers(ro):
            out = cache_path(model, epoch, pool, layer)
            if out.exists() and not force:
                if reusable(out, model, epoch, pool, layer):
                    log(f"features: {out.name} exists")
                    continue
                log(f"features: stale inputs for {out.name}; extracting again")
            cmd = [sys.executable, "-m", "src.features", *feature_args(model, epoch, pool, layer)]
            logfile = REPO / "exps/task1/log" / name / f"features{out.stem.split(name, 1)[-1] or '_mean'}.log"
            rc = run(cmd + ["--num_workers", cfg["num_workers"]], dry, env, REPO, logfile)
            if rc != 0 and int(cfg["num_workers"]) > 0:
                log(f"features: failed with {cfg['num_workers']} workers (see {logfile}); retrying with 0")
                rc = run(cmd + ["--num_workers", 0], dry, env, REPO, logfile)
            if rc != 0:
                die(f"features: extraction failed; see {logfile}")


def evaluation_inputs(model, data, epoch):
    paths = {LP_CSV, SPLITS / f"{data['select_split']}.csv"}
    for split, cohorts in C.test_sets(data).items():
        paths.add(SPLITS / f"{split}.csv")
        paths.update(SPLITS / f for f in cohorts.values() if f)
    inputs = {}
    for ro in model["readouts"]:
        pool = ro.get("pool", "mean")
        for layer in readout_layers(ro):
            path = cache_path(model, epoch, pool, layer)
            paths.add(path)
            inputs[path.name] = requested_inputs(model, epoch, pool, layer)
    return {"features": inputs,
            "files": {shown(p): digest(p) for p in paths}}


def evaluation_matches(cfg, epoch, out_json, inputs):
    csv_path = out_json.with_suffix(".csv")
    config_path = out_json.with_suffix(".config.yaml")
    try:
        saved = yaml.safe_load(config_path.read_text())
        result = json.loads(out_json.read_text())
        from src.evaluate import pid_set, summary
        sizes = {(split, name): len(pid_set(file, split)) for split, sets in C.test_sets(cfg["data"]).items()
                 for name, file in sets.items()}
        if result["inputs"] != inputs or result["csv_digest"] != digest(csv_path):
            return False
        with csv_path.open(newline="") as fh:
            actual = set()
            rows = {}
            for row in csv.DictReader(fh):
                key = (row["readout"], row["split"], row["test_set"], int(row["seed"]))
                n = int(row["n"])
                if n < 3 or n != sizes[key[1:3]] or key in actual or not valid_metrics(row):
                    return False
                actual.add(key)
                scores = {k: float(row[k]) for k in ("pearson", "spearman", "rmse", "val_spearman", "val_rmse")}
                rows.setdefault(key[0], []).append({"n": n, "test_set": key[2], **scores})
        for name, group in rows.items():
            if result["readouts"][name]["test_sets"] != summary(group):
                return False
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError, csv.Error):
        return False
    if not isinstance(saved, dict) or not isinstance(result, dict):
        return False
    data = cfg["data"]
    expected = {(ro["name"], split, cohort, seed)
                for ro in cfg["model"]["readouts"]
                for split, cohorts in C.test_sets(data).items()
                for cohort in cohorts for seed in range(data["seeds"])}

    def encoder(config):
        model = {k: v for k, v in config["model"].items() if k != "pretrain"}
        if isinstance(model.get("run_dir"), str):
            model["run_dir"] = model["run_dir"].replace("pretrain/exps/", "exps/pretrain/")
        return model

    return (isinstance(saved.get("model"), dict) and encoder(saved) == encoder(cfg)
            and actual == expected and saved.get("data") == data
            and result.get("epoch") == epoch and result.get("splits") == cfg["data"]["splits"]
            and result.get("seeds") == cfg["data"]["seeds"])


def stage_evaluate(cfg: dict, dry: bool, force: bool, overrides: list) -> None:
    model, data = cfg["model"], cfg["data"]
    name, out_dir = model["name"], cfg["out_dir"]
    out_csv, out_json = out_dir / f"{data['name']}.csv", out_dir / f"{data['name']}.json"
    epoch = resolve_epoch(model, dry)
    resolved = {**cfg, "model": {**model, "run_dir": shown(model["run_dir"])}, "out_dir": shown(out_dir)}
    if dry:
        log(f"would evaluate {[ro['name'] for ro in model['readouts']]} on {data['splits']} "
            f"({data['seeds']} seeds, GPU {cfg['gpu']}) into {shown(out_json)}")
        return
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    from src import evaluate as E  # noqa: E402  (imports torch: after CUDA_VISIBLE_DEVICES)

    inputs = evaluation_inputs(model, data, epoch)
    if not force and evaluation_matches(resolved, epoch, out_json, inputs):
        log(f"evaluate: {shown(out_json)} exists")
        return
    rows, result = [], {"inputs": inputs, "name": name, "data": data["name"], "overrides": overrides,
                        "run_dir": str(model["run_dir"]), "epoch": epoch, "condition": model["condition"],
                        "splits": data["splits"], "seeds": data["seeds"],
                        "git": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                              capture_output=True, text=True).stdout.strip(),
                        "readouts": {}}
    for ro in model["readouts"]:
        pool, layers = ro.get("pool", "mean"), readout_layers(ro)
        head_name = ro.get("head", "default")
        head = E.head_args(head_name, model["heads"])
        caches = {}
        for layer in layers:
            path = cache_path(model, epoch, pool, layer)
            features, meta = E.load_cache(path)
            expected = inputs["features"][path.name]
            if meta.get("inputs") != expected or pid_digest(features) != expected["pid_digest"]:
                die(f"evaluate: stale {path.name}; rerun the features stage")
            caches[layer] = (path, features)
        picked, val = layers[0], {}
        if len(layers) > 1:
            for layer, (path, features) in caches.items():
                val[layer] = E.validation_rho(features, head, data, "cuda")
                log(f"evaluate: {ro['name']} layer {layer}: {data['select_split']} val ρ {val[layer]:.4f} "
                    f"({data['select_seeds']} seeds)")
            picked = max(val, key=val.get)
        path, features = caches[picked]
        log(f"evaluate: {ro['name']} = {path.name}, head {head_name}")
        ro_rows = E.evaluate(features, head, data, "cuda", log=log)
        summ = E.summary(ro_rows)
        print(E.table(summ), flush=True)
        rows += [{"method": name, "readout": ro["name"], "layer": picked, **r,
                  "source": shown(path)} for r in ro_rows]
        result["readouts"][ro["name"]] = {"pool": pool, "layer": picked, "head": head_name,
                                          "layer_val_rho": val or None,
                                          "cache": shown(path), "test_sets": summ}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result["csv_digest"] = digest(out_csv)
    out_json.write_text(json.dumps(result, indent=1) + "\n")
    (out_dir / f"{data['name']}.config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    log(f"evaluate: wrote {shown(out_csv)} and {shown(out_json)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("overrides", nargs="*", help="Hydra overrides: model=<configs/model/ file> [data=...] [key=value]")
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma list from {','.join(STAGES)}")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--force", action="store_true", help="redo features and evaluate even if their outputs exist")
    args = ap.parse_intermixed_args()
    stages = [s for s in args.stages.split(",") if s]
    if set(stages) - set(STAGES):
        die(f"unknown stages {sorted(set(stages) - set(STAGES))}")
    cfg = C.compose(args.overrides)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu"])
    log(f"{cfg['model']['name']} on {cfg['data']['name']}: stages {','.join(stages)} ({' '.join(args.overrides)})")
    if "pretrain" in stages:
        stage_pretrain(cfg, args.dry_run)
    if "features" in stages:
        stage_features(cfg, args.dry_run, args.force)
    if "evaluate" in stages:
        stage_evaluate(cfg, args.dry_run, args.force, args.overrides)


if __name__ == "__main__":
    main()
