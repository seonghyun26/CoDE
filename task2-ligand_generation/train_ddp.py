"""DDP variant of train.py.

Differences vs train.py (all additive — math is preserved):
  * torch.distributed.init_process_group(backend="nccl") from torchrun env vars
  * DataParallel -> DistributedDataParallel
  * create_dataloaders(..., distributed=True, rank, world_size)
  * train_sampler.set_epoch(epoch) each epoch (shuffle correctness)
  * Rank-0 only: wandb.init, create_exp_dir write, save_checkpoint, sample().
  * cfg.bsz is interpreted PER-RANK in DDP (matches dataset/__init__.py contract
    and the comment in scripts/01a_train_xray100.sh). Effective batch
    size across the world is cfg.bsz * world_size.

Launch:
    torchrun --nproc_per_node=<W> train_ddp.py <hydra overrides>
"""
import contextlib
import logging
import math
import os
import time
from datetime import timedelta

import hydra
import torch
import torch.distributed as dist
import torchmetrics
import wandb
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from dataset import create_dataloaders
from voxbind.metrics import create_metrics_for_training
from voxbind.models import create_model
from voxbind.models.adamw import AdamW
from voxbind.models.ema import ModelEma
from voxbind.utils.base_utils import (
    AsyncCheckpointSaver, create_exp_dir, restore_training, resume_config, makedir, seed_everything,
)
from voxbind.utils.sampling_utils import sample_molecules
from voxbind.voxelizer import Voxelizer

logger = logging.getLogger("training-ddp")


def _unwrap(model):
    """Return the underlying module if model is wrapped in DP/DDP."""
    return model.module if hasattr(model, "module") else model


def _setup_ddp() -> tuple:
    """Initialize the default process group from torchrun env vars.

    Returns:
        (rank, local_rank, world_size)
    """
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl", init_method="env://", timeout=timedelta(hours=2)
    )
    return rank, local_rank, world_size


def _cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


class VoxelPrefetcher:
    """Overlaps GPU voxelization of batch N+1 with model compute on batch N.

    Identical to train.py.VoxelPrefetcher — duplicated here only to keep this
    file self-contained for the smoke test (no cross-imports of private
    helpers from train.py).
    """

    def __init__(self, loader, voxelizer, smooth_sigma, training=True, with_density=False,
                 raw_density=False):
        self.loader = loader
        self.voxelizer = voxelizer
        self.smooth_sigma = smooth_sigma
        self.training = training
        self.with_density = with_density
        self.raw_density = raw_density
        self.stream = torch.cuda.Stream()

    def _voxelize(self, batch):
        with torch.cuda.stream(self.stream):
            with torch.no_grad():
                voxels_lig = self.voxelizer.forward(batch["ligand"], num_channels=7)
                smooth_voxels_lig = add_noise_vox(voxels_lig, self.smooth_sigma)
                voxels_poc = self.voxelizer.forward(batch["pocket"], num_channels=4)
                if self.training:
                    voxels_poc[:math.ceil(.2 * voxels_poc.shape[0])].zero_()
                density, avail = None, None
                if (self.with_density or self.raw_density) and "xray_density" in batch:
                    density = batch["xray_density"].to(
                        self.voxelizer.device, non_blocking=True
                    ).unsqueeze(1)
                    if "xray_available" in batch:
                        avail = batch["xray_available"].to(
                            self.voxelizer.device, non_blocking=True
                        ).bool()
                        if not self.raw_density:
                            density = density * avail.view(-1, 1, 1, 1, 1).float()
        return voxels_lig, smooth_voxels_lig, voxels_poc, density, avail

    def __iter__(self):
        loader_it = iter(self.loader)
        try:
            next_batch = next(loader_it)
        except StopIteration:
            return

        next_out = self._voxelize(next_batch)

        for batch in loader_it:
            torch.cuda.current_stream().wait_stream(self.stream)
            cur_out = next_out
            next_out = self._voxelize(batch)
            yield cur_out

        torch.cuda.current_stream().wait_stream(self.stream)
        yield next_out

    def __len__(self):
        return len(self.loader)


@hydra.main(config_path="configs", config_name="config_train", version_base=None)
def main(cfg: DictConfig) -> None:
    assert torch.cuda.is_available(), "not a good idea to train on cpu..."
    rank, local_rank, world_size = _setup_ddp()
    is_main = (rank == 0)
    device = torch.device(f"cuda:{local_rank}")

    start_epoch = 0

    if cfg.resume is not None:
        cfg = resume_config(cfg)
    else:
        create_exp_dir(cfg, write=is_main, fresh=True)
    if world_size > 1:
        dist.barrier()
    logger.info(f"DDP: world_size={world_size} rank={rank} local_rank={local_rank}")
    if is_main:
        logger.info(f"n gpus visible to this rank: {torch.cuda.device_count()}")
        logger.info(f"saving experiments in: {cfg.output_dir}")
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("high")
    seed_everything(cfg.seed + rank)

    if is_main:
        logger.info("cfg:\n" + OmegaConf.to_yaml(cfg))

    if is_main and cfg.wandb:
        _tags = cfg.get("wandb_tags", None)
        _tags = list(_tags) if _tags else None
        wandb.init(
            project="voxbind",
            entity=cfg.get("wandb_entity"),
            config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
            name=cfg.exp_name,
            tags=_tags,
            dir=cfg.output_dir,
            resume="allow",
            settings=wandb.Settings(code_dir=".", init_timeout=300),
        )

    loader_train, loader_val, loader_sampling = create_dataloaders(
        cfg, distributed=True, rank=rank, world_size=world_size
    )
    n_train, n_val = len(loader_train.dataset), len(loader_val.dataset)
    if is_main:
        logger.info(f"training/val set size: {n_train}/{n_val}")
        _accum = max(1, int(cfg.get("accum_steps", 1)))
        logger.info(f"train batches per rank: {len(loader_train)} "
                    f"(effective batch = {cfg.bsz * world_size * _accum}, "
                    f"accum_steps={_accum})")

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed(cfg.seed)

    model = create_model(cfg, device=device)

    pretrained_path = cfg.get("pretrained_path", None)
    if pretrained_path:
        if cfg.resume is not None:
            if is_main:
                logger.info(">> resume set — ignoring pretrained_path (checkpoint has full state)")
        else:
            _ck = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            _sd = _ck.get("state_dict_ema") or _ck.get("state_dict")
            if _sd is None:
                raise KeyError(
                    f"{pretrained_path}: no 'state_dict_ema'/'state_dict' key "
                    f"(found {list(_ck.keys())})"
                )
            _missing, _unexpected = model.load_state_dict(_sd, strict=False)
            _density_branch = ("density_encoder.", "density_proj.", "context_proj.",
                               "token_trunk.", "token_proj.", "gsplat_head.")
            _stray = [k for k in _missing if not k.startswith(_density_branch)]
            _stray_unexpected = [k for k in _unexpected if not k.startswith(_density_branch)]
            if _stray_unexpected or _stray:
                raise RuntimeError(
                    f"warm start from {pretrained_path} is not architecture-compatible: "
                    f"unexpected={_stray_unexpected[:8]} stray_missing={_stray[:8]}"
                )
            if is_main:
                logger.info(
                    f">> warm start from {pretrained_path} "
                    f"(epoch {_ck.get('epoch')}): loaded {len(_sd)} denoiser tensors, "
                    f"{len(_missing)} density-branch tensors left at init "
                    f"(zero-init density_proj ⇒ output identical to source at step 0)"
                )
            del _ck, _sd

    criterion = torch.nn.MSELoss(reduction="sum").to(device)

    _gs_head = getattr(model, "gsplat_head", None)
    if _gs_head is not None:
        _head_ids = {id(p) for p in _gs_head.parameters()}
        _mult = float((cfg.model.get("gsplat", {}) or {}).get("lr_mult", 1.0))
        optimizer = AdamW([
            {"params": [p for p in model.parameters() if id(p) not in _head_ids],
             "name": "body", "lr": float(cfg.lr)},
            {"params": list(_gs_head.parameters()), "name": "gsplat_head",
             "lr": float(cfg.lr) * _mult},
        ], lr=cfg.lr, weight_decay=cfg.wd)
        if is_main:
            logger.info(f">> gsplat head lr = {float(cfg.lr) * _mult:g} (x{_mult:g}), body lr = {cfg.lr}")
    else:
        optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    optimizer.zero_grad()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main:
        logger.info(f"model has {(n_params/1e6):.02f}M parameters")

    voxelizer = Voxelizer(
        grid_dim=cfg.vox.grid_dim,
        resolution=cfg.vox.resolution,
        cubes_around=cfg.vox.cubes_around,
        device=device,
    )

    global_step = 0
    static_graph = bool(cfg.get("ddp_static_graph", False))
    if static_graph and max(1, int(cfg.get("accum_steps", 1))) > 1:
        if is_main:
            logger.warning(">> ddp_static_graph ignored: incompatible with "
                           "accum_steps>1 (DDP no_sync)")
        static_graph = False
    model.to(device)
    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=not static_graph,
            gradient_as_bucket_view=True,
            static_graph=static_graph,
        )
        if is_main:
            logger.info(f">> DDP static_graph={static_graph} "
                        f"find_unused_parameters={not static_graph}")
    model_ema = ModelEma(_unwrap(model), decay=.999)
    if cfg.resume is not None:
        start_epoch, global_step = restore_training(cfg, _unwrap(model), model_ema, optimizer)

    metrics_denoise, _ = create_metrics_for_training(device=device)

    val_cache = precompute_val_voxels(loader_val, voxelizer, cfg)

    if is_main:
        logger.info("start training...")
    epochs_iter = tqdm(
        range(start_epoch, cfg.num_epochs),
        desc="Epochs", disable=not is_main,
    )
    ckpt_saver = AsyncCheckpointSaver() if is_main else None
    for epoch in epochs_iter:
        t0 = time.time()

        # DistributedSampler needs set_epoch for proper shuffling
        if hasattr(loader_train.sampler, "set_epoch"):
            loader_train.sampler.set_epoch(epoch)

        train_metrics, global_step = train(
            cfg, loader_train, voxelizer, model, criterion, optimizer,
            metrics_denoise, model_ema,
            global_step=global_step,
        )

        val_metrics = val(
            cfg, loader_val, voxelizer, model_ema.module, criterion, metrics_denoise,
            val_cache=val_cache,
        )

        if is_main:
            if epoch > 0 and (epoch % 100 == 0 or epoch == cfg.num_epochs - 1):
                sample(cfg, loader_sampling, voxelizer, model_ema.module, epoch)

            log_metrics(epoch, train_metrics, val_metrics, time.time() - t0)
            if cfg.wandb:
                try:
                    wandb.log(
                        {"train": train_metrics, "val": val_metrics, "epoch": epoch},
                        step=global_step,
                    )
                except Exception as e:
                    logger.warning(f"wandb.log failed: {e}")

            ckpt_saver.save({
                "epoch": epoch,
                "global_step": global_step,
                "metrics": {"train": train_metrics, "val": val_metrics},
                "cfg": cfg,
                "state_dict": _unwrap(model).state_dict(),
                "state_dict_ema": model_ema.module.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, save_dir=cfg.output_dir)

        if world_size > 1:
            dist.barrier(device_ids=[local_rank])

        torch.cuda.empty_cache()

    if is_main and ckpt_saver is not None:
        ckpt_saver.wait()

    if world_size > 1:
        dist.barrier()
    _cleanup_ddp()


def train(
    cfg: DictConfig,
    loader: torch.utils.data.DataLoader,
    voxelizer: Voxelizer,
    model: torch.nn,
    criterion: torch.nn,
    optimizer: torch.optim,
    metrics: torchmetrics.MetricCollection,
    model_ema: torch.nn,
    global_step: int = 0,
) -> tuple:
    """Train one epoch. Returns (metrics_dict, new_global_step).

    `global_step` is incremented once per optimizer step so callers can use
    it as a wandb x-axis that stays monotonic across resumes.
    """
    metrics.reset()
    model.train()
    train_miou_interval = max(1, int(cfg.get("train_miou_interval", 8)))
    accum_steps = max(1, int(cfg.get("accum_steps", 1)))

    with_density = bool(cfg.model.get("with_density", False))
    _mdl = _unwrap(model)
    enc_sees_ligand = bool(getattr(_mdl, "density_encoder_sees_ligand", False))
    mask_lig = bool(getattr(_mdl, "density_mask_ligand", False))
    mask_thr = float(getattr(_mdl, "density_mask_threshold", 0.2))
    mask_dil = int(getattr(_mdl, "density_mask_dilate", 2))
    prefetcher = VoxelPrefetcher(
        loader, voxelizer, cfg.smooth_sigma,
        training=True, with_density=with_density,
    )
    n_batches = len(prefetcher)
    optimizer.zero_grad(set_to_none=True)
    for i, (voxels_lig, smooth_voxels_lig, voxels_poc, density, _avail) in enumerate(prefetcher):
        is_step = ((i + 1) % accum_steps == 0) or ((i + 1) == n_batches)

        sync_ctx = contextlib.nullcontext()
        if not is_step and hasattr(model, "no_sync"):
            sync_ctx = model.no_sync()
        with sync_ctx:
            dens_mask = (_mdl.ligand_occupancy_mask(voxels_lig, mask_thr, mask_dil)
                         if (mask_lig and density is not None) else None)
            _enc_lig = voxels_lig if enc_sees_ligand else None
            pred = model(smooth_voxels_lig, voxels_poc, density=density, dens_mask=dens_mask,
                         enc_ligand=_enc_lig)
            loss = criterion(pred, voxels_lig)
            loss.backward()

        if is_step:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            model_ema.update(_unwrap(model))
            global_step += 1

        metrics.update(
            loss.detach(), pred.detach(), voxels_lig,
            update_miou=(i % train_miou_interval == 0)
        )

        if cfg.debug and i == 10:
            break

    return metrics.compute(), global_step


def val(
    cfg: DictConfig,
    loader: torch.utils.data.DataLoader,
    voxelizer: Voxelizer,
    model: torch.nn,
    criterion: torch.nn,
    metrics: torchmetrics.MetricCollection,
    val_cache: dict = None,
) -> dict:
    """Evaluate — body identical to train.py.val()."""
    metrics.reset()
    model.eval()
    device = next(model.parameters()).device
    with_density = bool(cfg.model.get("with_density", False))
    mask_lig = bool(getattr(model, "density_mask_ligand", False))
    mask_thr = float(getattr(model, "density_mask_threshold", 0.2))
    mask_dil = int(getattr(model, "density_mask_dilate", 2))
    _enc_sees_lig = bool(getattr(model, "density_encoder_sees_ligand", False))

    with torch.no_grad():
        if val_cache is not None:
            voxels_lig_all = val_cache["voxels_lig"]
            voxels_poc_all = val_cache["voxels_poc"]
            density_all = val_cache.get("density") if (with_density or _enc_sees_lig) else None
            n = voxels_lig_all.shape[0]
            for i, start in enumerate(range(0, n, cfg.bsz)):
                voxels_lig = voxels_lig_all[start:start + cfg.bsz].to(device)
                voxels_poc = voxels_poc_all[start:start + cfg.bsz].to(device)
                density = density_all[start:start + cfg.bsz].to(device) if density_all is not None else None
                smooth_voxels_lig = add_noise_vox(voxels_lig, cfg.smooth_sigma)
                dens_mask = (model.ligand_occupancy_mask(voxels_lig, mask_thr, mask_dil)
                             if (mask_lig and density is not None) else None)
                pred = model(smooth_voxels_lig, voxels_poc, density=density, dens_mask=dens_mask,
                             enc_ligand=(voxels_lig if _enc_sees_lig else None))
                loss = criterion(pred, voxels_lig)
                metrics.update(loss, pred, voxels_lig)
                if cfg.debug and i == 10:
                    break
        else:
            prefetcher = VoxelPrefetcher(
                loader, voxelizer, cfg.smooth_sigma,
                training=False, with_density=with_density, raw_density=_enc_sees_lig,
            )
            for i, (voxels_lig, smooth_voxels_lig, voxels_poc, density, _av) in enumerate(prefetcher):
                dens_mask = (model.ligand_occupancy_mask(voxels_lig, mask_thr, mask_dil)
                             if (mask_lig and density is not None) else None)
                pred = model(smooth_voxels_lig, voxels_poc, density=density, dens_mask=dens_mask,
                             enc_ligand=(voxels_lig if getattr(model, "density_encoder_sees_ligand", False)
                                         else None))
                loss = criterion(pred, voxels_lig)
                metrics.update(loss, pred, voxels_lig)
                if cfg.debug and i == 10:
                    break

    return metrics.compute()


def sample(
    cfg: DictConfig,
    loader: torch.utils.data.DataLoader,
    voxelizer: Voxelizer,
    model: torch.nn,
    epoch: int,
) -> None:
    """Rank-0-only WJS sampling."""
    model = _unwrap(model)
    model.eval()

    dirname = os.path.join(cfg.output_dir, f"samples_training/{epoch:02d}")

    for pocket_id, batch in enumerate(loader):
        if pocket_id == cfg.wjs.n_targets:
            break
        makedir(dirname)
        logger.info(f"| sampling pocket {pocket_id}")
        target_dirname = os.path.join(dirname, f"target_{pocket_id:02d}")
        pocket, ligand_gt = batch["pocket"], batch["ligand"]
        sample_molecules(model, pocket, ligand_gt, voxelizer, target_dirname, cfg)


def precompute_val_voxels(
    loader_val: torch.utils.data.DataLoader,
    voxelizer: Voxelizer,
    cfg: DictConfig,
) -> dict:
    with_density = bool(cfg.model.get("with_density", False))
    logger.info(
        f"pre-computing val voxels (with_density={with_density})"
    )
    all_lig, all_poc, all_dens = [], [], []
    with torch.no_grad():
        for batch in loader_val:
            all_lig.append(voxelizer.forward(batch["ligand"], num_channels=7).cpu())
            all_poc.append(voxelizer.forward(batch["pocket"], num_channels=4).cpu())
            if (with_density or bool(cfg.model.get("density_encoder_sees_ligand", False))) \
                    and "xray_density" in batch:
                d = batch["xray_density"].unsqueeze(1)
                if "xray_available" in batch:
                    d = d * batch["xray_available"].view(-1, 1, 1, 1, 1).float()
                all_dens.append(d.cpu())

    cache = {
        "voxels_lig": torch.cat(all_lig, 0),
        "voxels_poc": torch.cat(all_poc, 0),
    }
    if all_dens:
        cache["density"] = torch.cat(all_dens, 0)
    return cache


def add_noise_vox(voxels: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma > 0:
        return voxels + torch.empty_like(voxels).normal_(0, sigma)
    return voxels


def log_metrics(epoch: int, train_metrics: dict, val_metrics: dict, time: float) -> None:
    all_metrics = [train_metrics, val_metrics]
    metrics_names = ["train", "val"]
    logger.info(f"epoch: {epoch} ({time:.2f}s)")
    for split, metric in zip(metrics_names, all_metrics):
        if metric is None:
            continue
        str_ = f"[{split}]"
        for k, v in metric.items():
            str_ += f" | {k}: {v:.2f}" if k == "loss" else f" | {k}: {v:.4f}"
        logger.info(str_)


if __name__ == "__main__":
    main()
