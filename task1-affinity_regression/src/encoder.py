"""The frozen encoder: its checkpoint, its token forward and the readouts that pool those tokens.

load_encoder() restores the EMA encoder of a pretraining run (exps/pretrain/<run>) at one epoch;
encode_pooled() runs a batch through it and pools the patch tokens into one vector per complex
(mean, max, meanstd, groupmean, groupstats, groupmeanstd), optionally averaged over cube rotations.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

from . import _threads  # noqa: F401  (before numpy and torch: caps their CPU threads)

import torch
from omegaconf import OmegaConf
from voxbind.models.density_vit import DensityViT

from .cache import readout_suffix as readout_suffix
from .paths import REPO


EXPS_ROOT = REPO / "exps" / "pretrain"
EXPS = {
    "atomblob":               EXPS_ROOT / "260606_atomblob_vit_mae_40m_invfreq_pretrain",
    "atomblob_ligvdw":        EXPS_ROOT / "260609_atomblob_vit_mae_40m_invfreq_v5_ligvdw_pretrain",
    "atomblob_density":       EXPS_ROOT / "260526_atomblob_density_vit_mae_40m_pretrain",
    "atomblob_weighted":      EXPS_ROOT / "260528_atomblob_vit_mae_40m_weighted_pretrain",
    "atomblob_merged_density": EXPS_ROOT / "260530_atomblob_merged_density_vit_mae_40m_weighted_pretrain",
    "atomblob_merged_density_gradmag": EXPS_ROOT / "260603_atomblob_merged_density_vit_mae_40m_weighted_v4_gradmag_ligvdw_pretrain",
    "atomblob_density_gradmag": EXPS_ROOT / "260604_atomblob_density_vit_mae_40m_weighted_v1_gradmag_ligvdw_pretrain",
    "roleblob_density_gradmag":            EXPS_ROOT / "260623_plinder_otf_roleblob_cdg_vit_mask050_pretrain",
    "roleblob_density_gradmag_channelvit": EXPS_ROOT / "260623_plinder_otf_roleblob_cdg_channelvit_mask050_pretrain",
}

EXPS_OVERRIDE: dict[tuple[str, str], Path] = {
    ("atomblob_density",        "v5"): EXPS_ROOT / "260606_atomblob_density_vit_mae_40m_invfreq_v5_pretrain",
    ("atomblob_ligvdw",         "v5"): EXPS_ROOT / "260609_atomblob_vit_mae_40m_invfreq_v5_ligvdw_pretrain",
    ("atomblob_density_gradmag", "v5"): EXPS_ROOT / "260606_atomblob_density_gradmag_vit_mae_40m_invfreq_v5_pretrain",
    ("density_gradmag", "v5"): EXPS_ROOT / "260606_density_vit_mae_40m_xray_v5_gradmag_pretrain",
    ("roleblob_density_gradmag",            "v5"): EXPS_ROOT / "260623_plinder_otf_roleblob_cdg_vit_mask050_pretrain",
    ("roleblob_density_gradmag_channelvit", "v5"): EXPS_ROOT / "260623_plinder_otf_roleblob_cdg_channelvit_mask050_pretrain",
}


def resolve_exp(condition: str, version: str) -> Path:
    """Pick the encoder exp dir for a (condition, voxel_version) pair.

    A (condition, version) override wins; otherwise fall back to the base EXPS
    map. Checked explicitly (not dict.get with an EXPS[...] default) so that
    conditions that exist ONLY in EXPS_OVERRIDE — e.g. density_gradmag, which
    has no version-agnostic EXPS entry — resolve instead of KeyError-ing on the
    eagerly-evaluated default.
    """
    if (condition, version) in EXPS_OVERRIDE:
        return EXPS_OVERRIDE[(condition, version)]
    return EXPS[condition]


def _radius_embed_from_cfg(m) -> "dict | None":
    """Reconstruct RadiusAtomEmbed kwargs from a saved cfg.model (None if radius_embed_k<=0).
    Mirrors the assembly in train_density.py so the probe rebuilds the SAME encoder arch
    (the learnable radius→k atom embedding lives in encoder.*, so it must be present to load)."""
    rek = int(m.get("radius_embed_k", 0))
    if rek <= 0:
        return None
    from voxbind.constants import vdw_radius
    LIG_EL = ["C", "O", "N", "S", "F", "Cl", "P"]
    POC_EL = ["C", "O", "N", "S"]
    n_lig = int(m.get("n_channels_ligand", 7))
    n_poc = int(m.get("n_channels_pocket", 4))
    def _radii(elems, n):
        return [vdw_radius(elems[i]) if i < len(elems) else vdw_radius("C") for i in range(n)]
    n_pt = int(m.n_in_channels) - (n_lig + n_poc)
    scales_cfg = m.get("radius_embed_scales", None)
    scales = [float(s) for s in scales_cfg] if scales_cfg is not None else [0.0]
    return {"lig_radii": _radii(LIG_EL, n_lig), "poc_radii": _radii(POC_EL, n_poc),
            "k": rek, "hidden": int(m.get("radius_embed_hidden", 16)), "n_passthrough": n_pt,
            "scales": scales}


def resolve_epoch(exp_dir: Path, epoch) -> int:
    """--epoch N, or `best`: the epoch the trainer kept as its best-validation checkpoint."""
    if str(epoch) != "best":
        return int(epoch)
    for name in ("checkpoint_final.json", "checkpoint_best.json"):
        record = exp_dir / name
        if record.exists():
            return int(json.loads(record.read_text())["epoch"])
    raise SystemExit(f"--epoch best: {exp_dir} has no checkpoint_best.json (runs before "
                     f"2026-10 have none); pass --epoch N")


def checkpoint_path(exp_dir: Path, epoch: int) -> Path:
    """checkpoint_eNNNN.pth.tar. Mid-run the best epoch may exist only as checkpoint_best."""
    path = exp_dir / f"checkpoint_e{epoch:04d}.pth.tar"
    if not path.exists():
        for kind in ("final", "best"):
            record = exp_dir / f"checkpoint_{kind}.json"
            weights = exp_dir / f"checkpoint_{kind}.pth.tar"
            if weights.is_file() and record.is_file() and int(json.loads(record.read_text())["epoch"]) == epoch:
                return weights
    return path


def load_encoder(exp_dir: Path, epoch: int, device: str, cfg=None) -> DensityViT:
    """Instantiate DensityViT from the exp's cfg.yaml and load EMA weights."""
    cfg = cfg if cfg is not None else OmegaConf.load(exp_dir / "cfg.yaml")
    m = cfg.model

    encoder = DensityViT(
        grid_dim     = cfg.vox.grid_dim,
        patch_size   = m.patch_size,
        n_in_channels= m.n_in_channels,
        c_out        = m.n_channels // 2,
        dim          = m.dim,
        depth        = m.depth,
        n_heads      = m.heads,
        mlp_ratio    = m.mlp_ratio,
        dropout      = m.dropout,
        pos_encoding = m.get("pos_encoding", "learnable"),
        patch_embed_mode = m.get("patch_embed_mode",
                                 "channel_group" if m.get("channel_groups", None) else "fused"),
        channel_groups   = (tuple(m.channel_groups) if m.get("channel_groups", None) else None),
        n_memory_tokens  = int(m.get("n_memory_tokens", 0)),
        radius_embed     = _radius_embed_from_cfg(m),
    )

    ckpt_path = checkpoint_path(exp_dir, epoch)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = ckpt["encoder_state_dict_ema"]
    stripped = {k[len("encoder."):]: v for k, v in raw.items() if k.startswith("encoder.")}
    encoder.load_state_dict(stripped, strict=True)
    print(f"  loaded {len(stripped)} weights from {ckpt_path.name} (epoch={ckpt.get('epoch')})")
    return encoder.to(device).eval()


def forward_tokens(encoder: DensityViT, x: torch.Tensor) -> torch.Tensor:
    """(B, n_in, G, G, G) → (B, T_patch, D) post-norm patch tokens (memory tokens
    excluded) — the forward up to `encoder.norm` that the probe mean-pools. Stops
    before `decoder_proj` (the MAE recon head is irrelevant to the pooled rep).

    Delegates to `encoder.forward_features`, which handles BOTH the fused patch
    embed and channel_group / ChA encoders (where `encoder.patch_embed` is None and
    memory tokens are prepended through the trunk). Grad-capable (no @no_grad) so the
    end-to-end fine-tune path can backprop into the encoder. For a fused encoder this
    is identical to the previous inline patch_embed→blocks→norm path.
    """
    return encoder.forward_features(x)


@torch.no_grad()
def encode_tokens(encoder: DensityViT, x: torch.Tensor) -> torch.Tensor:
    """No-grad wrapper around `forward_tokens` for frozen feature extraction."""
    return forward_tokens(encoder, x)


def forward_tokens_at(encoder: DensityViT, x: torch.Tensor, layer: int = 0) -> torch.Tensor:
    """Patch tokens (B, T_patch, D) after transformer block `layer` (1-indexed), memory
    tokens excluded. layer 0 (or the last block) is `forward_features`: post-norm tokens of
    the full trunk. An intermediate block returns its raw output (no final LayerNorm)."""
    depth = len(encoder.blocks)
    if layer in (0, depth):
        return encoder.forward_features(x)
    if not 1 <= layer < depth:
        raise ValueError(f"layer={layer} outside 1..{depth}")
    z = encoder._prepend_memory(encoder._tokenize(x))
    for blk in encoder.blocks[:layer]:
        z = blk(z, rope=encoder.rope)
    return z[:, encoder.n_memory_tokens:] if encoder.memory_tokens is not None else z


def group_stats(tokens: torch.Tensor, n_groups: int) -> torch.Tensor:
    """(B, nG·N, D) channel-group tokens → (B, (2+nG)·D) = [mean over all tokens, std over
    all tokens, per-group std over that group's N patches]. Groups are contiguous blocks of
    N tokens (ChannelViT order), so a group's std is how much each channel varies across the
    box within one modality (ligand / pocket / density / gradmag)."""
    B, T, D = tokens.shape
    per_group = tokens.view(B, n_groups, T // n_groups, D).std(dim=2)
    return torch.cat([tokens.mean(dim=1), tokens.std(dim=1), per_group.reshape(B, n_groups * D)], dim=1)


def cfg_n_groups(cfg) -> int:
    """Number of channel-group token sets the encoder built from this cfg (1 = fused)."""
    m = cfg.model
    mode = m.get("patch_embed_mode", "channel_group" if m.get("channel_groups", None) else "fused")
    if mode == "fused":
        return 1
    return 3 if _radius_embed_from_cfg(m) else len(m.channel_groups)


def check_layer(layer: int, depth: int) -> int:
    """Validate --layer against the encoder depth (0 = last block)."""
    if not 0 <= layer <= depth:
        raise ValueError(f"--layer {layer} outside 0..{depth} (0 = last block)")
    return layer


POOLS = ["mean", "max", "meanstd", "groupmean", "groupstats"]


def readout_feature_dim(pool: str, dim: int, n_groups: int) -> int:
    return {"meanstd": 2 * dim, "groupmean": n_groups * dim,
            "groupstats": (2 + n_groups) * dim}.get(pool, dim)


def _perm_parity(p: tuple) -> int:
    """+1 for an even permutation, -1 for odd (inversion-count parity)."""
    s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


def octahedral_ops() -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """The 24 PROPER rotations of a cubic grid, as (axis-permutation, sign-flips).

    Each op is a signed permutation of the 3 spatial axes whose determinant is +1
    (parity(perm)·∏signs == +1) → a proper rotation, NOT a mirror (molecules are
    chiral, so reflections are deliberately excluded). Identity is first. Applied via
    permute+flip so it is EXACT — no interpolation — which is valid here because every
    input channel (atom-blob density, ρ, ‖∇ρ‖) is a scalar field, not a vector field.
    """
    ops = []
    for perm in itertools.permutations(range(3)):
        ps = _perm_parity(perm)
        for signs in itertools.product((1, -1), repeat=3):
            if ps * signs[0] * signs[1] * signs[2] == 1:
                ops.append((perm, signs))
    ident = ((0, 1, 2), (1, 1, 1))
    ops.sort(key=lambda o: o != ident)
    return ops


def apply_octahedral(x: torch.Tensor, op) -> torch.Tensor:
    """Apply one proper cube rotation (from `octahedral_ops`) to the 3 trailing spatial
    dims of x=(B, C, X, Y, Z). permute reorders the axes, flip negates the -1 ones."""
    perm, signs = op
    x = x.permute(0, 1, 2 + perm[0], 2 + perm[1], 2 + perm[2])
    flip = [2 + i for i, s in enumerate(signs) if s == -1]
    if flip:
        x = torch.flip(x, dims=flip)
    return x.contiguous()


@torch.no_grad()
def encode_pooled(encoder: DensityViT, x: torch.Tensor, tta_ops=None, pool: str = "mean",
                  layer: int = 0) -> torch.Tensor:
    """(B, n_in, G,G,G) → (B, D) pooled feature. tta_ops=None → single forward
    (identical to the untouched path). Otherwise average the pooled feature over the
    given cube rotations (test-time rotation averaging ≈ a poor-man's rotation-invariant
    encoder; probes whether orientation-averaging helps novel-pose / novel-protein
    generalization).

    pool='mean' (default) → mean-pool patch tokens (B, D), bit-identical to before.
    pool='cls_concat' → ChA-MAE hybrid concat(mean-pool patches, CLS/memory tokens)
    (B, (1+l)*D); requires the encoder to have n_memory_tokens>0.
    pool='groupstats' → `group_stats` of the tokens, (B, (2+nG)*D).
    pool='max' → max over tokens (B, D); 'meanstd' → [mean, std] (B, 2D); 'groupmean' → each
    channel group's token mean, concatenated (B, nG*D).
    layer>0 reads the tokens after that block instead of the last (see forward_tokens_at)."""
    def _one(xx):
        if pool == "cls_concat":
            return encoder.forward_features_cls_concat(xx)
        tokens = forward_tokens_at(encoder, xx, layer)
        if pool == "groupstats":
            return group_stats(tokens, encoder.n_groups)
        if pool == "groupmean":
            B, T, D = tokens.shape
            return tokens.view(B, encoder.n_groups, T // encoder.n_groups, D).mean(dim=2).reshape(B, -1)
        if pool == "meanstd":
            return torch.cat([tokens.mean(dim=1), tokens.std(dim=1)], dim=1)
        if pool == "max":
            return tokens.max(dim=1).values
        return tokens.mean(dim=1)
    if not tta_ops:
        return _one(x)
    acc = None
    for op in tta_ops:
        p = _one(apply_octahedral(x, op))
        acc = p if acc is None else acc + p
    return acc / len(tta_ops)
