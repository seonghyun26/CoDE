import math
import random
import torch
from typing import Tuple, Union, List

from voxbind.constants import N_POCKET_ELEMENTS, N_LIGAND_ELEMENTS
from voxbind.models.density_vit import DensityViT
from voxbind.models.mae_ops import (attenuate_density, gaussian_blur3d,
                                    gradient_magnitude3d, per_sample_zscore,
                                    protein_attenuation_field)
from voxbind.models.unet3d import UNet3D, ResidualBlock


FUSION_MODES = (
    "proj_sum",
    "proj_pocket",
    "token_concat",
    "encoder_replace",
    "cross_attn",
)


def validate_fusion(name: str) -> str:
    if name not in FUSION_MODES:
        raise ValueError(f"fusion must be one of {FUSION_MODES}, got {name!r}")
    return name


def _intra_patch_offsets(grid_dim: int, patch: int) -> torch.Tensor:
    """(1, 3, G, G, G) — each voxel's position WITHIN its own patch, normalised to [-1, 1].

    A ViT token is constant across the p³ voxels of its patch, so a per-voxel MLP fed the
    broadcast token alone cannot tell those voxels apart on the density side. One axis per
    channel restores a position-dependent readout without reusing the frozen MAE basis.

    Grid-index space, which is the augmented frame both branches already share: the rotation
    augmentation is 90° axis swaps/flips, so it maps grid indices to grid indices and patch
    boundaries stay aligned. Deterministic ⇒ registered non-persistent (never in a checkpoint).
    """
    off = (torch.arange(grid_dim) % patch).float() / max(patch - 1, 1) * 2.0 - 1.0
    shape = (1, 1, grid_dim, grid_dim, grid_dim)
    return torch.cat([
        off.view(1, 1, -1, 1, 1).expand(shape),
        off.view(1, 1, 1, -1, 1).expand(shape),
        off.view(1, 1, 1, 1, -1).expand(shape),
    ], dim=1).contiguous()


class VoxBind(torch.nn.Module):
    def __init__(
        self,
        n_channels_ligand: int = N_LIGAND_ELEMENTS,
        n_channels_pocket: int = N_POCKET_ELEMENTS,
        n_channels: int = 64,
        ch_mults: Union[Tuple[int, ...], List[int]] = (1, 2, 2, 4),
        is_attn: Union[Tuple[bool, ...], List[int]] = (False, False, True, True),
        n_blocks: int = 2,
        n_groups: int = 32,
        dropout: float = 0.1,
        smooth_sigma: float = 0.0,
        with_density: bool = False,
        with_gradmag: bool = False,
        density_encoder_type: str = "cnn",
        density_encoder_blocks: int = 1,
        density_grid_dim: int = 64,
        density_vit_patch: int = 8,
        density_vit_dim: int = 192,
        density_vit_depth: int = 6,
        density_vit_heads: int = 6,
        density_vit_mlp_ratio: int = 4,
        density_vit_dropout: float = 0.1,
        density_vit_patch_embed_mode: str = "fused",
        density_vit_channel_groups=None,
        density_vit_n_memory_tokens: int = 0,
        density_vit_n_in_channels: int = None,
        density_mask_ligand: bool = False,
        density_mask_threshold: float = 0.2,
        density_mask_dilate: int = 2,
        density_encoder_sees_ligand: bool = False,
        density_encoder_amp: bool = False,
        density_noise_alpha: float = 1.0,
        density_noise_sigma: float = 0.0,
        density_drop_ligand_tokens: bool = True,
        density_attenuate: bool = False,
        density_attenuate_sigma: float = 7.0,
        density_attenuate_quantile: float = 0.90,
        density_attenuate_strength: float = 1.0,
        density_attenuate_noise_sigma: float = 7.0,
        fusion: str = "proj_sum",
        density_cond_dropout: float = 0.0,
        density_proj_hidden: int = None,
        density_proj_kernel: int = 1,
        density_token_spatial_norm: bool = True,
        density_token_norm_gamma: float = 1.0,
        density_token_group_dim: int = 256,
        density_token_c: int = 64,
        density_token_kernel: int = 3,
        density_token_hidden: int = 64,
        density_token_offsets: bool = True,
        decoder: str = "conv",
        gsplat: dict = None,
        verbose: bool = False
    ):
        """
        VoxBind is a class that represents the VoxBind model.

        Args:
            n_channels_ligand (int): Number of channels for the ligand input. Defaults to N_LIGAND_ELEMENTS.
            n_channels_pocket (int): Number of channels for the pocket input. Defaults to N_POCKET_ELEMENTS.
            n_channels (int): Number of channels in the model. Defaults to 64.
            ch_mults (Union[Tuple[int, ...], List[int]]): Channel multipliers for each block in the UNet3D.
            Defaults to (1, 2, 2, 4).
            is_attn (Union[Tuple[bool, ...], List[int]]): Attention flag for each block in the UNet3D.
            Defaults to (False, False, True, True).
            n_blocks (int): Number of blocks in the UNet3D. Defaults to 2.
            n_groups (int): Number of groups in the ResidualBlock. Defaults to 32.
            dropout (float): Dropout rate. Defaults to 0.1.
            smooth_sigma (float): Sigma value for smoothing. Defaults to 0.0.
            with_density (bool): If True, add a density_encoder branch that accepts a
                single-channel Gaussian density map (e.g. an atom-blob or X-ray crop). The branch is
                summed with the ligand and pocket encodings. Checkpoint-compatible: old
                checkpoints load fine with with_density=False (default). Defaults to False.
            density_encoder_type (str): "cnn" (default; Conv3d + N×ResidualBlock, matches
                the 260521 density-MAE pretrained encoder) or "vit" (pure 3D ViT, matches
                the 260522 density-ViT-MAE pretrained encoder; see `models/density_vit.py`).
                Output shape is `(B, n_channels//2, G, G, G)` in both cases, so the
                downstream zero-init `density_proj` fusion is unchanged.
            density_encoder_blocks (int): cnn-only — ResidualBlocks in the density_encoder.
                Set to 4 to match the 260521 cnn-MAE pretrained encoder.
            density_grid_dim (int): vit-only — input grid dim (G). Must divide
                `density_vit_patch`. Defaults to 64 (matches voxbind default).
            density_vit_patch, density_vit_dim, density_vit_depth, density_vit_heads,
            density_vit_mlp_ratio, density_vit_dropout: vit-only hyperparameters.
            verbose (bool): Flag to print the number of parameters in the model. Defaults to False.
        """
        super().__init__()

        fusion = validate_fusion(fusion)

        _ctx_dim = int(density_vit_dim) if fusion == "cross_attn" else None
        self.unet3d = UNet3D(
            n_channels // 2,
            n_channels,
            n_channels,
            ch_mults,
            is_attn,
            n_blocks,
            n_groups,
            dropout,
            smooth_sigma,
            ctx_dim=_ctx_dim,
            verbose=False
        )

        self.smooth_sigma = smooth_sigma
        self.n_channels_ligand = n_channels_ligand
        self.n_channels_pocket = n_channels_pocket
        self.with_density = with_density
        self.with_gradmag = with_gradmag
        self.density_mask_ligand = bool(density_mask_ligand)
        self.density_mask_threshold = float(density_mask_threshold)
        self.density_mask_dilate = int(density_mask_dilate)
        self.density_encoder_sees_ligand = bool(density_encoder_sees_ligand)
        self.density_cond_dropout = float(density_cond_dropout)
        self.density_noise_alpha = float(density_noise_alpha)
        self.density_noise_sigma = float(density_noise_sigma)
        self.density_drop_ligand_tokens = bool(density_drop_ligand_tokens)
        self.density_attenuate = bool(density_attenuate)
        self.density_attenuate_sigma = float(density_attenuate_sigma)
        self.density_attenuate_quantile = float(density_attenuate_quantile)
        self.density_attenuate_strength = float(density_attenuate_strength)
        self.density_attenuate_noise_sigma = float(density_attenuate_noise_sigma)
        self.fusion = fusion

        self.ligand_encoder = ResidualBlock(
            n_channels_ligand, n_channels // 2, n_groups=0, dropout=0
        )
        if self.fusion != "encoder_replace":
            self.pocket_encoder = ResidualBlock(
                n_channels_pocket, n_channels // 2, n_groups=0, dropout=0
            )
        if with_density:
            n_dens_in = (int(density_vit_n_in_channels)
                         if density_vit_n_in_channels is not None
                         else (2 if with_gradmag else 1))
            self.density_n_in = n_dens_in
            self.density_full_voxel = (n_dens_in == n_channels_ligand + n_channels_pocket + 2)
            self.density_coords_only = (n_dens_in == n_channels_ligand + n_channels_pocket)
            self.density_atomblob_in = self.density_full_voxel or self.density_coords_only
            if self.density_coords_only and density_encoder_type != "vit":
                raise ValueError(
                    "density_vit_n_in_channels=n_lig+n_poc (coords-only conditioning) "
                    f"requires density_encoder_type='vit', got {density_encoder_type!r}"
                )
            if self.density_full_voxel and density_encoder_type != "vit":
                raise ValueError(
                    "density_vit_n_in_channels=13 (full-voxel conditioning) requires "
                    f"density_encoder_type='vit', got {density_encoder_type!r}"
                )
            if density_encoder_type == "vit":
                self.density_encoder = DensityViT(
                    grid_dim=density_grid_dim,
                    patch_size=density_vit_patch,
                    n_in_channels=n_dens_in,
                    c_out=n_channels // 2,
                    dim=density_vit_dim,
                    depth=density_vit_depth,
                    n_heads=density_vit_heads,
                    mlp_ratio=density_vit_mlp_ratio,
                    dropout=density_vit_dropout,
                    patch_embed_mode=density_vit_patch_embed_mode,
                    channel_groups=density_vit_channel_groups,
                    n_memory_tokens=density_vit_n_memory_tokens,
                )
            elif density_encoder_type == "cnn":
                _dens_groups = min(n_groups, n_channels // 2) if n_groups > 0 else 0
                _enc_layers = [
                    torch.nn.Conv3d(n_dens_in, n_channels // 2, kernel_size=3, padding=1),
                    torch.nn.SiLU(),
                ]
                for _ in range(density_encoder_blocks):
                    _enc_layers.append(
                        ResidualBlock(n_channels // 2, n_channels // 2,
                                      n_groups=_dens_groups, dropout=dropout)
                    )
                self.density_encoder = torch.nn.Sequential(*_enc_layers)
            else:
                raise ValueError(
                    f"density_encoder_type must be 'cnn' or 'vit', got {density_encoder_type!r}"
                )
            self.density_encoder_type = density_encoder_type
            self.density_encoder_amp = bool(density_encoder_amp)
            if self.fusion not in ("encoder_replace", "cross_attn", "token_concat"):
                proj_hidden = (int(density_proj_hidden)
                               if density_proj_hidden is not None else None)
                proj_kernel = int(density_proj_kernel)
                if proj_kernel not in (1, 3):
                    raise ValueError(
                        f"density_proj_kernel must be 1 or 3, got {proj_kernel}"
                    )
                if proj_hidden is None and proj_kernel == 1:
                    self.density_proj = torch.nn.Conv3d(
                        n_channels, n_channels // 2, kernel_size=1
                    )
                    torch.nn.init.zeros_(self.density_proj.weight)
                    torch.nn.init.zeros_(self.density_proj.bias)
                else:
                    proj_hidden = proj_hidden or n_channels
                    self.density_proj = torch.nn.Sequential(
                        torch.nn.Conv3d(
                            n_channels, proj_hidden,
                            kernel_size=proj_kernel, padding=proj_kernel // 2,
                        ),
                        torch.nn.SiLU(),
                        torch.nn.Conv3d(proj_hidden, n_channels // 2, kernel_size=1),
                    )
                    torch.nn.init.zeros_(self.density_proj[-1].weight)
                    torch.nn.init.zeros_(self.density_proj[-1].bias)

        if self.fusion == "encoder_replace":
            if not (self.with_density and getattr(self, "density_full_voxel", False)):
                raise ValueError(
                    "fusion='encoder_replace' requires with_density=True and full-voxel density encoding "
                    "(density_vit.n_in_channels=13) so the frozen encoder carries the pocket."
                )
            self.context_proj = ResidualBlock(
                n_channels // 2, n_channels // 2, n_groups=0, dropout=0
            )

        if self.fusion == "token_concat":
            if not (self.with_density and density_encoder_type == "vit"):
                raise ValueError(
                    "fusion='token_concat' requires with_density=True and density_encoder_type='vit' "
                    "(it consumes the encoder's patch tokens directly)."
                )
            n_tok_groups = 1
            if density_vit_patch_embed_mode == "channel_group" and density_vit_channel_groups:
                n_tok_groups = len(density_vit_channel_groups)
                if self.density_drop_ligand_tokens and self.density_atomblob_in:
                    n_tok_groups -= 1
            self.density_token_groups = int(n_tok_groups)
            self.density_token_c = int(density_token_c)
            self.density_token_offsets = bool(density_token_offsets)
            self.density_token_spatial_norm = bool(density_token_spatial_norm)
            self.density_token_norm_gamma = float(density_token_norm_gamma)
            _tok_w = self.density_token_groups * int(density_vit_dim)
            _tg = int(density_token_group_dim or 0)
            _kt = int(density_token_kernel)
            if _kt not in (1, 3):
                raise ValueError(f"density_token_kernel must be 1 or 3, got {_kt}")
            _trunk = []
            if _tg > 0:
                _trunk += [torch.nn.Conv3d(_tok_w, self.density_token_groups * _tg,
                                           kernel_size=1, groups=self.density_token_groups),
                           torch.nn.SiLU()]
                _tok_w = self.density_token_groups * _tg
            _trunk += [torch.nn.Conv3d(_tok_w, self.density_token_c,
                                       kernel_size=_kt, padding=_kt // 2),
                       torch.nn.SiLU()]
            self.token_trunk = torch.nn.Sequential(*_trunk)
            if self.density_token_offsets:
                self.register_buffer(
                    "_patch_offsets",
                    _intra_patch_offsets(int(density_grid_dim), int(density_vit_patch)),
                    persistent=False,
                )
            _tok_in = (n_channels // 2 + self.density_token_c
                       + (3 if self.density_token_offsets else 0))
            self.token_proj = torch.nn.Sequential(
                torch.nn.Conv3d(_tok_in, int(density_token_hidden), kernel_size=1),
                torch.nn.SiLU(),
                torch.nn.Conv3d(int(density_token_hidden), n_channels // 2, kernel_size=1),
            )
            torch.nn.init.zeros_(self.token_proj[-1].weight)
            torch.nn.init.zeros_(self.token_proj[-1].bias)

        self.final_ligand = torch.nn.Conv3d(
            n_channels, n_channels_ligand, kernel_size=(3, 3, 3), padding=(1, 1, 1)
        )

        self.decoder = str(decoder)
        if self.decoder == "gsplat":
            from voxbind.models.gsplat_head import GaussianSplatHead
            gs = dict(gsplat or {})
            self.gsplat_head = GaussianSplatHead(
                in_channels=n_channels,
                n_out_channels=n_channels_ligand,
                grid_dim=int(density_grid_dim),
                stride=int(gs.get("stride", 4)),
                gaussians_per_anchor=int(gs.get("gaussians_per_anchor", 2)),
                hidden=int(gs.get("hidden", 256)),
                sigmas=tuple(float(s) for s in gs.get("sigmas", (1.2, 2.0, 3.0))),
                offset_bound=float(gs.get("offset_bound", 3.0)),
                cutoff_sigma=float(gs.get("cutoff_sigma", 3.0)),
                init_amplitude=float(gs.get("init_amplitude", 0.05)),
            )
            for p in self.final_ligand.parameters():
                p.requires_grad = False
        elif self.decoder != "conv":
            raise ValueError(f"unknown decoder {self.decoder!r} (expected 'conv' or 'gsplat')")

        if verbose:
            n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f">> model has {(n_params/1e6):.02f}M parameters")

    @staticmethod
    def ligand_occupancy_mask(ligand_clean: torch.Tensor,
                              threshold: float = 0.2,
                              dilate: int = 2) -> torch.Tensor:
        """Binary occupancy mask (B, 1, G, G, G) of the CLEAN ligand's footprint.

        Sum the ligand atom-type channels, threshold, then optionally dilate by
        `dilate` voxels (max-pool) so the mask covers the x-ray density envelope that
        spills a little beyond the atom-blob cores. Derived from the clean ligand voxel
        grid (i.e. from the ligand coordinates), NOT the noisy input — the caller must
        pass the ground-truth/reference ligand.
        """
        occ = ligand_clean.sum(dim=1, keepdim=True)
        m = (occ > threshold).float()
        if dilate and dilate > 0:
            k = 2 * dilate + 1
            m = torch.nn.functional.max_pool3d(m, kernel_size=k, stride=1, padding=dilate)
        return m

    def _blend_density_noise(self, density: torch.Tensor) -> torch.Tensor:
        """d = a*d + (1-a)*noise with a = `density_noise_alpha` (global scalar).

        a=1 returns `density` untouched (identity, not a numerically-equal copy), so every
        existing config and checkpoint reproduces bit-for-bit. Intended as a TEST-TIME
        dose-response knob: sweeping a from 1 -> 0 measures how much the trained model
        relies on the density channel at all, with a=0 the random-density lower bound.
        """
        a = float(getattr(self, "density_noise_alpha", 1.0))
        if density is None or a >= 1.0:
            return density
        noise = torch.randn_like(density)
        sig = float(getattr(self, "density_noise_sigma", 0.0))
        if sig > 0:
            noise = gaussian_blur3d(noise, sig)
            noise = noise / noise.std().clamp(min=1e-6)
        return a * density + (1.0 - a) * noise

    def _density_encoder_input(self, pocket: torch.Tensor,
                               density: torch.Tensor,
                               dens_mask: torch.Tensor = None,
                               enc_ligand: torch.Tensor = None) -> torch.Tensor:
        """Build the tensor fed to the (frozen) density_encoder.

        Default field mode: the encoder is a density-only / density+gradmag ViT-MAE,
        so the input IS the density field (passed straight through; the caller already
        supplies 1 or 2 channels).

        Full-voxel mode (Path B, n_in=13): the encoder is a combined
        atomblob_density_gradmag ViT-MAE that was pretrained on the full voxel
        [ lig-atom, poc-atom, density, gradmag ]. We reconstruct that channel layout
        here — pocket atoms + density + on-the-fly ‖∇ρ‖ (z-scored, exactly as in
        pretraining), with the LIGAND-atom channels zeroed (masked): the ligand is the
        generation target and is not available to condition on. The frozen MAE encoder
        was trained with masked inputs, so an all-zero ligand block is in-distribution.

        Leak-removal (density_mask_ligand): when `dens_mask` (B,1,G,G,G, the clean
        ligand footprint) is supplied, the density AND gradmag are additionally zeroed
        inside that region so the encoder cannot read the co-crystal ligand's own
        electron density. gradmag is computed from the UNMASKED density first (to avoid
        a spurious sharp edge at the mask boundary) and then blanked in the region.

        Global noise blend (density_noise_alpha): d = a*d + (1-a)*noise, a GLOBAL scalar
        (no spatial structure — that is the separate soft alpha-field idea). a=1 is an
        exact no-op; a=0 replaces the map with pure noise, i.e. the "random density"
        lower-bound condition. Applied BEFORE gradmag is derived so channel 12 is the
        gradient of the map the encoder actually sees — deriving it first would leave the
        real density's edges in gradmag and defeat the whole point.
        `density_noise_sigma`>0 blurs the noise to that voxel scale first (1 vox = 0.25 A)
        so its gradient statistics resemble real density; 0 = literal white randn, which
        makes gradmag strongly OOD and conflates "density removed" with "gradmag broken".
        """
        density = self._blend_density_noise(density)
        if self.density_attenuate and density is not None:
            alpha = protein_attenuation_field(
                pocket.sum(dim=1, keepdim=True),
                sigma_vox=self.density_attenuate_sigma,
                quantile=self.density_attenuate_quantile,
                strength=self.density_attenuate_strength,
            )
            density = attenuate_density(density, alpha, self.density_attenuate_noise_sigma)
        if not self.density_atomblob_in:
            return density
        B, _, G, _, _ = density.shape
        if self.density_encoder_sees_ligand and enc_ligand is not None:
            lig0 = enc_ligand.to(density.dtype)
        else:
            lig0 = density.new_zeros(B, self.n_channels_ligand, G, G, G)
        if self.density_coords_only:
            return torch.cat([lig0, pocket], dim=1)
        gradmag = per_sample_zscore(gradient_magnitude3d(density))
        if self.density_mask_ligand and dens_mask is not None:
            keep = 1.0 - dens_mask
            density = density * keep
            gradmag = gradmag * keep
        return torch.cat([lig0, pocket, density, gradmag], dim=1)

    def _encode_density(self, enc_in: torch.Tensor, return_tokens: bool = False,
                        tokens_only: bool = False):
        """Run the density encoder, optionally in bf16 (see `density_encoder_amp`).

        Only the encoder forward is autocast — `_density_encoder_input` (gradmag +
        z-score) stays fp32, and the result is cast back to fp32 so the downstream
        fusion conv and the whole denoiser see exactly the dtype they always did.
        """
        def _run(z):
            if tokens_only:
                return self.density_encoder.forward_features(z)
            return self.density_encoder(z, return_tokens=return_tokens)

        if not (self.density_encoder_amp and enc_in.is_cuda):
            return _run(enc_in)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = _run(enc_in)
        if return_tokens and not tokens_only:
            vox, tok = out
            return vox.float(), tok.float()
        return out.float()

    def _density_token_grid(self, enc_in: "torch.Tensor") -> "torch.Tensor":
        """v4: frozen-encoder patch tokens → (B, density_token_c, G, G, G).

        Every voxel receives the (channel-reduced) token of the patch it belongs to. The
        whole trunk runs on the g_p³ token grid and only then broadcasts -- 512 positions
        instead of G³ = 262,144, so capacity there is ~500x cheaper than capacity after the
        broadcast, which is why the trunk is wide and the per-voxel MLP is thin.
        """
        tok = self._encode_density(enc_in, tokens_only=True)
        g_p = self.density_encoder.g_p
        n_patch = g_p ** 3
        if (self.density_drop_ligand_tokens and self.density_atomblob_in
                and tok.shape[1] > n_patch):
            tok = tok[:, n_patch:]
        if tok.shape[1] != self.density_token_groups * n_patch:
            raise ValueError(
                f"v4: expected {self.density_token_groups} token group(s) x {n_patch} patches, "
                f"got {tok.shape[1]} tokens — check density_vit.channel_groups."
            )
        B, D = tok.shape[0], tok.shape[2]
        nG = self.density_token_groups
        tok = (tok.reshape(B, nG, n_patch, D)
                  .permute(0, 1, 3, 2)
                  .reshape(B, nG * D, g_p, g_p, g_p))
        if self.density_token_spatial_norm:
            mu = tok.mean(dim=(2, 3, 4), keepdim=True)
            var = tok.var(dim=(2, 3, 4), unbiased=False, keepdim=True)
            tok = (tok - self.density_token_norm_gamma * mu) / torch.sqrt(var + 1e-6)
        tok = self.token_trunk(tok)
        p = self.density_encoder.patch_size
        return (tok.repeat_interleave(p, dim=2)
                   .repeat_interleave(p, dim=3)
                   .repeat_interleave(p, dim=4))

    def _drop_density_residual(self, delta: "torch.Tensor") -> "torch.Tensor":
        """Zero the density residual on a random subset of the batch, training only.

        The frozen encoder gives the density branch no regularization of its own: it is
        held in eval() and its train() is overridden, so `density_vit.dropout` never
        fires (models/__init__.py). Without this the model sees the density on every
        single example and has no reason not to lean on it.

        The residual is masked rather than `x_dens`, because zeroing the encoder output
        does not produce a density-free example: density_proj still contributes its bias
        and the x half of its input. Killing the residual leaves `x` untouched, which is
        exactly the density-free baseline the zero-init was chosen to reproduce -- so a
        dropped sample trains the same path the model must fall back to.

        That path is also what makes classifier-free guidance possible at sampling time:
        with a density-free branch the model has actually trained on, predictions can be
        extrapolated as pred_free + w * (pred_dens - pred_free) to dial the condition
        up or down without retraining.

        density_cond_dropout=0.0 (default) returns delta untouched, so existing runs and
        every checkpoint trained before this are bit-for-bit unaffected.
        """
        if not self.training or self.density_cond_dropout <= 0:
            return delta
        keep = torch.rand(delta.shape[0], device=delta.device) >= self.density_cond_dropout
        return delta * keep.view(-1, *([1] * (delta.dim() - 1))).to(delta.dtype)

    def forward(
        self,
        ligand: torch.Tensor,
        pocket: torch.Tensor,
        density: torch.Tensor = None,
        dens_mask: torch.Tensor = None,
        enc_ligand: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass of the VoxBind model.

        Args:
            ligand (torch.Tensor): Input tensor for the ligand. Shape (B, 7, G, G, G).
            pocket (torch.Tensor): Input tensor for the pocket. Shape (B, 4, G, G, G).
            density (torch.Tensor, optional): density map (atom-blob or X-ray crop),
                shape (B, 1, G, G, G), or (B, 2, G, G, G) = [density, gradmag] when
                with_gradmag=True. Only used when with_density=True.
                Defaults to None (standard baseline behaviour).

        Returns:
            torch.Tensor: Output tensor of the model.
        """
        if self.fusion == "encoder_replace":
            enc_in = self._density_encoder_input(pocket, density, dens_mask=dens_mask,
                                                 enc_ligand=enc_ligand)
            x_dens = self._encode_density(enc_in)
            x = self.ligand_encoder(ligand) + self.context_proj(x_dens)
        elif self.fusion == "cross_attn":
            x = self.ligand_encoder(ligand) + self.pocket_encoder(pocket)
            if self.with_density and density is not None:
                enc_in = self._density_encoder_input(pocket, density, dens_mask=dens_mask)
                _, dens_ctx = self._encode_density(enc_in, return_tokens=True)
                if self.density_drop_ligand_tokens and self.density_atomblob_in:
                    n_per_group = self.density_encoder.g_p ** 3
                    if dens_ctx.shape[1] > n_per_group:
                        dens_ctx = dens_ctx[:, n_per_group:]
            else:
                dens_ctx = None
            x = self.unet3d(x, None, ctx=dens_ctx)
            x = self.unet3d.act(x)
            return self.gsplat_head(x) if self.decoder == "gsplat" else self.final_ligand(x)
        elif self.fusion == "token_concat":
            x = self.ligand_encoder(ligand) + self.pocket_encoder(pocket)
            if self.with_density and density is not None:
                enc_in = self._density_encoder_input(pocket, density, dens_mask=dens_mask,
                                                     enc_ligand=enc_ligand)
                tok = self._density_token_grid(enc_in)
                if tok.shape[-3:] != x.shape[-3:]:
                    raise ValueError(
                        f"v4: token grid {tuple(tok.shape[-3:])} != voxel grid "
                        f"{tuple(x.shape[-3:])}; density_grid_dim must equal the ligand grid."
                    )
                parts = [x, tok]
                if self.density_token_offsets:
                    parts.append(self._patch_offsets.to(x.dtype)
                                 .expand(x.shape[0], -1, -1, -1, -1))
                x = x + self._drop_density_residual(
                    self.token_proj(torch.cat(parts, dim=1)))
        elif self.fusion == "proj_pocket":
            x_poc = self.pocket_encoder(pocket)
            if self.with_density and density is not None:
                enc_in = self._density_encoder_input(pocket, density, dens_mask=dens_mask,
                                                 enc_ligand=enc_ligand)
                x_dens = self._encode_density(enc_in)
                x_poc = x_poc + self._drop_density_residual(
                    self.density_proj(torch.cat([x_poc, x_dens], dim=1)))
            x = self.ligand_encoder(ligand) + x_poc
        else:
            x = self.ligand_encoder(ligand) + self.pocket_encoder(pocket)
            if self.with_density and density is not None:
                enc_in = self._density_encoder_input(pocket, density, dens_mask=dens_mask,
                                                 enc_ligand=enc_ligand)
                x_dens = self._encode_density(enc_in)
                x = x + self._drop_density_residual(
                    self.density_proj(torch.cat([x, x_dens], dim=1)))

        x = self.unet3d(x, None)
        x = self.unet3d.act(x)
        x = self.gsplat_head(x) if self.decoder == "gsplat" else self.final_ligand(x)

        return x

    def score(self, y: torch.Tensor, pocket: torch.Tensor,
              density: torch.Tensor = None,
              dens_mask: torch.Tensor = None,
              enc_ligand: torch.Tensor = None) -> torch.Tensor:
        """
        Calculates the score function.

        Args:
            y (torch.Tensor): The y tensor.
            pocket (torch.Tensor): The pocket tensor.
            density (torch.Tensor, optional): X-ray density map (B,1,G,G,G). Defaults to None.
            dens_mask (torch.Tensor, optional): clean-ligand footprint (B,1,G,G,G) used to
                blank density+gradmag in the ligand region. Defaults to None.

        Returns:
            torch.Tensor: The calculated base score tensor.
        """
        xhat = self.forward(y, pocket, density=density, dens_mask=dens_mask,
                            enc_ligand=enc_ligand)
        return (xhat - y) / (self.smooth_sigma ** 2)

    def initialize_y_v(
        self,
        vox_pockets: torch.Tensor,
        ligand_gt: torch.Tensor,
        smooth_sigma: float,
        chain_init: str = "denovo"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Initializes the y and v tensors for the walk-jump sampling.

        Args:
            vox_pockets (torch.Tensor): The vox_pockets tensor.
            ligand_gt (torch.Tensor): The ligand_gt tensor.
            smooth_sigma (float): The smooth_sigma value.
            chain_init (str, optional): The chain initialization method. Defaults to "denovo".

        Returns:
            torch.Tensor: The initialized y tensor.
            torch.Tensor: The initialized v tensor.
        """
        n_channels = N_LIGAND_ELEMENTS
        grid_dim = vox_pockets.shape[-1]
        n_chains = vox_pockets.shape[0]

        y = torch.cuda.FloatTensor(n_chains, n_channels, grid_dim, grid_dim, grid_dim)
        y.normal_(0, smooth_sigma)

        if chain_init == "ligand":
            y += ligand_gt
        elif chain_init == "denovo":
            mask_pocket = get_pocket_mask(vox_pockets, n_channels)
            noise = torch.cuda.FloatTensor(y.shape).uniform_(0, 1)
            noise[mask_pocket] = 0
            y += noise

        return y, torch.zeros_like(y)

    @torch.no_grad()
    def wjs_jump_step(self, y: torch.Tensor, pocket: torch.Tensor,
                      density: torch.Tensor = None,
                      dens_mask: torch.Tensor = None,
                      enc_ligand: torch.Tensor = None) -> torch.Tensor:
        """
        Performs the jump step of the walk-jump sampling.

        Args:
            y (torch.Tensor): The y tensor.
            pocket (torch.Tensor): The pocket tensor.
            density (torch.Tensor, optional): X-ray density map (B,1,G,G,G). Defaults to None.
            dens_mask (torch.Tensor, optional): clean-ligand footprint (B,1,G,G,G). Defaults to None.
            enc_ligand (torch.Tensor, optional): reference-ligand grid handed to the frozen
                density encoder when density_encoder_sees_ligand=true. Ignored otherwise, so
                the density-free and non-reference paths are unaffected. Defaults to None.

        Returns:
            torch.Tensor: The estimated "clean" samples xhats.
        """
        return self.forward(y, pocket, density=density, dens_mask=dens_mask,
                            enc_ligand=(enc_ligand if self.density_encoder_sees_ligand
                                        else None))

    @torch.no_grad()
    def wjs_walk_steps(
        self,
        y: torch.Tensor,
        v: torch.Tensor,
        pocket: torch.Tensor,
        mask: torch.Tensor = None,
        n_steps: int = 100,
        friction: float = 1.,
        lipschitz: float = 1.,
        density: torch.Tensor = None,
        dens_mask: torch.Tensor = None,
        enc_ligand: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Performs `n_steps` walk steps of the walk-jump sampling.

        Args:
            y (torch.Tensor): The y tensor.
            v (torch.Tensor): The v tensor.
            pocket (torch.Tensor): The pocket tensor.
            mask (torch.Tensor, optional): The mask tensor. Defaults to None.
            n_steps (int, optional): The number of steps. Defaults to 100.
            friction (float, optional): The friction value. Defaults to 1..
            lipschitz (float, optional): The lipschitz value. Defaults to 1..
            density (torch.Tensor, optional): X-ray density map (B,1,G,G,G). Defaults to None.

        Returns:
            torch.Tensor: The updated y tensor.
            torch.Tensor: The updated v tensor.
        """
        gamma = friction
        u = pow(lipschitz, -1)
        zeta1 = math.exp(-gamma)
        zeta2 = math.exp(-2 * gamma)
        delta = self.smooth_sigma / 2

        for _ in range(n_steps):
            with torch.no_grad():
                y += delta * v / 2
            psi = self.score(y, pocket, density=density, dens_mask=dens_mask,
                             enc_ligand=(enc_ligand if self.density_encoder_sees_ligand
                                         else None))
            with torch.no_grad():
                noise = torch.randn_like(y)
                if mask is not None:
                    noise[mask] = 0.
                    psi[mask] = 0.
                v += u * delta * psi / 2
                v = zeta1 * v + u * delta * psi / 2 + math.sqrt(u * (1 - zeta2)) * noise
                y += delta * v / 2
        torch.cuda.empty_cache()
        return y, v

    def sample(
            self,
            pocket: torch.Tensor,
            ligand: torch.Tensor,
            warmup_wjs: int = 400,
            steps: int = 100,
            max_steps: int = 100,
            chain_init: str = "denovo",
            mask_pocket: bool = True,
            n_chains: int = 48,
            threshold: float = .2,
            density: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Performs the walk-jump sampling.

        Args:
            pocket (torch.Tensor): The pocket tensor.
            ligand (torch.Tensor): The ligand tensor.
            warmup_wjs (int, optional): The number of warmup wjs steps. Defaults to 0.
            steps (int, optional): The number of steps per iteration. Defaults to 100.
            max_steps (int, optional): The maximum number of steps. Defaults to 100.
            chain_init (str, optional): The chain initialization method. Defaults to "denovo".
            mask_pocket (bool, optional): Whether to mask the pocket. Defaults to True.
            threshold (float, optional): The threshold value. Defaults to .2.
            density (torch.Tensor, optional): X-ray density map (1,1,G,G,G). Defaults to None.

        Returns:
            torch.Tensor: The generated voxels.
        """
        self.eval()
        if ligand is None:
            chain_init = "denovo"

        N = n_chains if n_chains < 10 else 10
        assert n_chains % N == 0, "n_chains must be divisible by N"
        pocket = pocket.repeat(N, 1, 1, 1, 1)
        ligand = ligand.repeat(N, 1, 1, 1, 1)
        if density is not None:
            density = density.repeat(N, 1, 1, 1, 1)
        rand_rots = [
            [random.choice([[2, 3], [3, 4], [2, 4], [3, 2], [4, 3], [4, 2], None]) for _ in range(N)],
            [random.randint(1, 4) for _ in range(N)]
        ]
        pocket = rotate_batch_voxel_grids(pocket, rand_rots)
        ligand = rotate_batch_voxel_grids(ligand, rand_rots)
        if density is not None:
            density = rotate_batch_voxel_grids(density, rand_rots)

        y, v = self.initialize_y_v(pocket, ligand, self.smooth_sigma, chain_init)

        def _dmask(lig_grid):
            if not (self.density_mask_ligand and density is not None and lig_grid is not None):
                return None
            return self.ligand_occupancy_mask(
                lig_grid, self.density_mask_threshold, self.density_mask_dilate)

        if warmup_wjs > 0:
            mask_warmup = get_pocket_mask(pocket, n_channels=N_LIGAND_ELEMENTS)
            y, v = self.wjs_walk_steps(y, v, pocket, mask_warmup, warmup_wjs,
                                       density=density, dens_mask=_dmask(ligand),
                                       enc_ligand=ligand)
        y, v = y.repeat(n_chains // N, 1, 1, 1, 1), v.repeat(n_chains // N, 1, 1, 1, 1)
        pocket, ligand = pocket.repeat(n_chains // N, 1, 1, 1, 1), ligand.repeat(n_chains // N, 1, 1, 1, 1)
        if density is not None:
            density = density.repeat(n_chains // N, 1, 1, 1, 1)
        rand_rots[0] = rand_rots[0] * (n_chains // N)
        rand_rots[1] = rand_rots[1] * (n_chains // N)

        mask = None
        if mask_pocket:
            mask = get_pocket_mask(pocket, n_channels=N_LIGAND_ELEMENTS)

        dens_mask_main = _dmask(ligand)

        voxels = []
        for _ in range(0, max_steps, steps):
            y, v = self.wjs_walk_steps(y, v, pocket, mask, steps, density=density,
                                       dens_mask=dens_mask_main, enc_ligand=ligand)

            xhats = self.wjs_jump_step(y, pocket, density=density, dens_mask=dens_mask_main,
                                       enc_ligand=ligand)

            nz = (xhats > 0).float().mean().item()
            flat = xhats.flatten()
            if flat.numel() > 1_000_000:
                idx = torch.randint(flat.numel(), (1_000_000,), device=flat.device)
                stat_sample = flat[idx]
            else:
                stat_sample = flat
            print(
                f"[sample] xhats stats before threshold={threshold:.2f}: "
                f"min={xhats.min():.4f}  max={xhats.max():.4f}  "
                f"mean={xhats.mean():.4f}  "
                f"p25={stat_sample.quantile(0.25):.4f}  p50={stat_sample.quantile(0.50):.4f}  "
                f"p75={stat_sample.quantile(0.75):.4f}  p90={stat_sample.quantile(0.90):.4f}  "
                f"p95={stat_sample.quantile(0.95):.4f}  p99={stat_sample.quantile(0.99):.4f}  "
                f"frac>0={nz:.4f}  "
                f"frac>{threshold:.2f}={(xhats > threshold).float().mean().item():.4f}"
            )
            xhats[xhats < threshold] = 0
            xhats = unrotate_voxel_grids(xhats, rand_rots)
            voxels.append(xhats)

        voxels = torch.concat(voxels, axis=0)

        return voxels


def rotate_batch_voxel_grids(batch: torch.Tensor, rand_rots: list):
    """
    Rotate a batch of voxel grids based on random rotations.

    Args:
        batch (torch.Tensor): The input batch of voxel grids.
        rand_rots (list): A list of random rotations for each voxel grid in the batch.

    Returns:
        torch.Tensor: The rotated batch of voxel grids.
    """
    batch_sz = batch.shape[0]
    rot_batch = []
    for i in range(batch_sz):
        rand_rot, n_rots = rand_rots[0][i], rand_rots[1][i]
        if rand_rot is not None:
            rot_i = batch[i:i + 1]
            for j in range(n_rots):
                rot_i = torch.rot90(rot_i, k=1, dims=rand_rot)
        else:
            rot_i = batch[i:i + 1].clone()
        rot_batch.append(rot_i)

    return torch.cat(rot_batch, 0)


def unrotate_voxel_grids(xhats: torch.Tensor, rand_rots: list):
    """
    Unrotates the voxel grids based on the given random rotations.

    Args:
        xhats (torch.Tensor): The input voxel grids.
        rand_rots (list): The list of random rotations.

    Returns:
        torch.Tensor: The unrotated voxel grids.
    """
    unrot_gen_vox_ligands = []
    for i, xhat in enumerate(xhats):
        rand_rot = rand_rots[0][i]
        if rand_rot is None:
            unrot_i = xhat.unsqueeze(0)
        else:
            n_rots = rand_rots[1][i]
            unrot_i = xhat.unsqueeze(0)
            for j in range(n_rots):
                unrot_i = torch.rot90(unrot_i, k=1, dims=rand_rot[::-1])
        unrot_gen_vox_ligands.append(unrot_i)
    unrot_gen_vox_ligands = torch.concat(unrot_gen_vox_ligands)
    return unrot_gen_vox_ligands


def get_pocket_mask(pocket: torch.Tensor, n_channels: int = 7):
    """
    Generate a mask for the given pocket tensor.

    Args:
        pocket (torch.Tensor): The input pocket tensor.
        n_channels (int, optional): The number of channels in the mask. Defaults to 7.

    Returns:
        torch.Tensor: The generated mask tensor.
    """
    mask = ((pocket > 0).float().sum(1) > 0)
    mask = torch.Tensor(mask).unsqueeze(1).repeat(1, n_channels, 1, 1, 1).cuda()
    return mask.bool()
