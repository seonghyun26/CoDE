import contextlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from tempfile import TemporaryDirectory
import hydra
import numpy as np
from omegaconf import OmegaConf
import os
import random
import torch
import warnings
from pathlib import Path


def seed_everything(seed: int) -> None:
    """Seed everything

    This function sets the seed for random number generators in various libraries to ensure reproducibility.

    Args:
        seed (int): The seed value to be used for seeding the random number generators.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.benchmark = True


def makedir(path: str) -> None:
    """Create a directory if it doesn't exist.

    Args:
        path (str): The path to the directory.
    """
    os.makedirs(path, exist_ok=True)


def create_exp_dir(cfg: OmegaConf, write: bool = True, *, fresh=False) -> None:
    """Resolve cfg.output_dir / cfg.exp_name from Hydra; optionally write cfg.yaml.

    Args:
        cfg: config file for the experiment.
        write: when True (default), create the output dir and dump cfg.yaml.
            DDP callers should set write=False on non-main ranks so only rank 0
            performs the filesystem side-effects, while all ranks still get the
            correct cfg.output_dir / cfg.exp_name set on cfg.
    """
    cfg.output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    cfg.exp_name = os.path.basename(cfg.output_dir)
    if write:
        makedir(cfg.output_dir)
        if fresh and any(Path(cfg.output_dir).glob("checkpoint*.pth.tar")):
            raise FileExistsError(f"Use resume or a new experiment directory: {cfg.output_dir}")
        with open(Path(cfg.output_dir) / "cfg.yaml", "x" if fresh else "w") as f:
            f.write(OmegaConf.to_yaml(cfg))


def _write_checkpoint(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        pending.write_bytes(data)
        pending.replace(path)


def _serialize(state):
    with BytesIO() as stream:
        torch.save(state, stream)
        return stream.getvalue()


def save_checkpoint(state, save_dir, chkp_name="checkpoint.pth.tar"):
    _write_checkpoint(Path(save_dir) / chkp_name, _serialize(state))


class AsyncCheckpointSaver:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def save(self, state, save_dir, chkp_name="checkpoint.pth.tar"):
        self.wait()
        self.pending = self.executor.submit(_write_checkpoint, Path(save_dir) / chkp_name, _serialize(state))

    def wait(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None


def resume_config(cfg):
    directory = Path(cfg.resume).resolve()
    checkpoint = directory / "checkpoint.pth.tar"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    recorded = torch.load(checkpoint, map_location="meta", weights_only=False).get("cfg")
    saved = OmegaConf.create(recorded) if recorded else OmegaConf.load(directory / "cfg.yaml")
    saved.output_dir = saved.resume = str(directory)
    saved.wandb = cfg.wandb
    saved.wandb_entity = cfg.get("wandb_entity")
    saved.resume_epoch = cfg.resume_epoch
    hydra_cfg = hydra.core.hydra_config.HydraConfig
    overrides = hydra_cfg.get().overrides.task if hydra_cfg.initialized() else []
    for override in overrides:
        key = override.partition("=")[0].lstrip("+")
        data_path = key.startswith("dset.") and key.endswith(("_dir", "_file"))
        if data_path or key in ("num_epochs", "wjs") or key.startswith("wjs."):
            OmegaConf.update(saved, key, OmegaConf.select(cfg, key), merge=False)
    return saved


def _load_weights(model, weights):
    expected = model.state_dict().keys()
    while weights and weights.keys() != expected:
        prefix = next(iter(weights)).partition(".")[0] + "."
        if prefix not in ("module.", "_orig_mod.") or not all(k.startswith(prefix) for k in weights):
            break
        weights = {key[len(prefix):]: value for key, value in weights.items()}
    model.load_state_dict(weights)


def load_checkpoint(model, pretrained_path, optimizer=None, best_model=True, map_location=None):
    name = "best_checkpoint.pth.tar" if best_model else "checkpoint.pth.tar"
    checkpoint = torch.load(Path(pretrained_path) / name, weights_only=False, map_location=map_location)
    if optimizer is not None:
        _load_weights(model, checkpoint.get("state_dict") or checkpoint["state_dict_ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        return model, optimizer, checkpoint["epoch"]
    _load_weights(model, checkpoint.get("state_dict_ema") or checkpoint["state_dict"])
    return model, checkpoint["epoch"]


def restore_training(cfg, model, ema, optimizer):
    path = Path(cfg.output_dir) / "checkpoint.pth.tar"
    state = torch.load(path, weights_only=False, map_location="cpu")
    if "state_dict" not in state:
        warnings.warn("EMA-only checkpoint: resuming from averaged weights, not the original training weights.")
    _load_weights(model, state.get("state_dict") or state["state_dict_ema"])
    _load_weights(ema.module, state.get("state_dict_ema") or state["state_dict"])
    optimizer.load_state_dict(state["optimizer"])
    epoch = int(state["epoch"]) + 1 if cfg.resume_epoch is None else int(cfg.resume_epoch)
    return epoch, int(state.get("global_step", 0))


def supress_stdout(func):
    """
    A decorator that suppresses the standard output (stdout) of a function.

    Args:
        func: The function to be decorated.

    Returns:
        The decorated function.
    """
    def wrapper(*a, **ka):
        with open(os.devnull, 'w') as devnull:
            with contextlib.redirect_stdout(devnull):
                return func(*a, **ka)
    return wrapper
