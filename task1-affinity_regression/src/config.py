"""configs/ composed into one checked config: one encoder (configs/model/) on one data protocol (configs/data/).

    main.py model=ab7v2p1_clean [data=lp_pdbbind] [key=value ...]     Hydra override syntax

compose() returns a plain dict with model, data and the run keys of configs/main.yaml; with
complete=True it also fills the defaults and resolves the folders (run_dir, out_dir, gpu).
"""
from __future__ import annotations

import os

from .paths import REPO, TASK

CONFIGS = TASK / "configs"
TOP = {"model", "data", "gpu", "num_workers", "out_dir"}
MODEL = {"name", "run_dir", "epoch", "condition", "features_args", "pretrain", "readouts", "heads"}
DATA = {"name", "splits", "test_sets", "seeds", "select_seeds", "select_split", "drop_covalent"}
PRETRAIN = {"experiment": None, "gpus": None, "overrides": []}
READOUT = {"name", "pool", "layer", "layers", "head"}


def _unknown(where: str, cfg: dict, allowed: set) -> None:
    if set(cfg) - allowed:
        raise SystemExit(f"config: unknown {where} keys {sorted(set(cfg) - allowed)}; allowed {sorted(allowed)}")


def compose(overrides: list, complete: bool = True) -> dict:
    from hydra import compose as hydra_compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = hydra_compose(config_name="main", overrides=list(overrides))
    cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=complete)
    _unknown("top-level", cfg, TOP)
    _unknown("model", cfg["model"], MODEL)
    _unknown("data", cfg["data"], DATA)
    return check(cfg) if complete else cfg


def test_sets(data: dict) -> dict:
    """split -> {test set: pid file or None} for the splits data.splits lists, in that order."""
    undefined = [s for s in data["splits"] if s not in data["test_sets"]]
    if undefined:
        raise ValueError(f"data.splits lists {undefined}, which data.test_sets does not define")
    sets = {s: dict(data["test_sets"][s]) for s in data["splits"]}
    names = [t for named in sets.values() for t in named]
    if len(names) != len(set(names)):
        raise ValueError(f"a test set name is used by two splits: {names}")
    return sets


def check(cfg: dict) -> dict:
    """Defaults filled and every key checked; run_dir and out_dir as absolute paths."""
    model, data = cfg["model"], cfg["data"]
    pre = model["pretrain"]
    if pre is not None:
        _unknown("model.pretrain", pre, set(PRETRAIN))
        model["pretrain"] = pre = {**PRETRAIN, **pre}
        if pre["gpus"] is None:
            pre["gpus"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        if type(pre["gpus"]) is int:
            pre["gpus"] = str(pre["gpus"])
        if not pre["experiment"] or not pre["gpus"]:
            raise SystemExit("config: model.pretrain needs experiment and gpus (or GPUs from 99_chain.sh)")
    for ro in model["readouts"]:
        if set(ro) - READOUT or "name" not in ro:
            raise SystemExit(f"config: a readout has keys {sorted(ro)}; allowed {sorted(READOUT)}, name required")
        if isinstance(ro.get("head", "default"), str) and ro.get("head", "default") not in model["heads"]:
            raise SystemExit(f"config: readout {ro['name']} names head {ro['head']}, not in model.heads")
    try:
        test_sets(data)
    except ValueError as e:
        raise SystemExit(f"config: {e}")
    if data["select_split"] not in data["test_sets"]:
        raise SystemExit(f"config: data.select_split {data['select_split']} is not in data.test_sets")
    if cfg["gpu"] is None:
        cfg["gpu"] = int(str(pre["gpus"]).replace("-", ",").split(",")[0]) if pre else 0
    model["run_dir"] = REPO / (model["run_dir"] or f"exps/pretrain/{model['name']}")
    cfg["out_dir"] = REPO / (cfg["out_dir"] or f"exps/task1/{model['name']}")
    return cfg
