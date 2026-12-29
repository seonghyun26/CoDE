"""The PDBbind voxel crops an encoder reads, laid out as its pretraining input.

infer_feature_spec() reads the input layout (atom channels, density, gradmag) from the encoder's
cfg; load_voxels_for() assembles one complex's channels from dataset/data/pdbbind/voxels_v5 and the
atom voxels, and _ExtractDataset feeds them to feature extraction.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import _threads  # noqa: F401  (before numpy and torch: caps their CPU threads)

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from voxbind.models.mae_ops import gradient_magnitude3d
from voxbind.models.mae_ops import per_sample_zscore

from .paths import PDBBIND


VOXELS = "v5"


def voxel_dir_for(version: str = VOXELS) -> Path:
    """The voxel directory, dataset/data/pdbbind/voxels_v5."""
    return PDBBIND / f"voxels_{version}"


@dataclass(frozen=True)
class FeatureSpec:
    """How a pretrained encoder expects PDBbind voxels to be assembled."""

    input_mode: str
    with_gradmag: bool
    ligand_radius: float
    atom_source: str
    needs_atoms: bool
    needs_density: bool
    expected_channels: int
    with_diff: bool = False
    gradmag_source: str = "density"
    in_offset: int = 0


def _fallback_input_mode(condition: str) -> str:
    """Map legacy condition labels to the training `input_mode` vocabulary."""
    if condition == "density_gradmag":
        return "density"
    if condition in ("atomblob_weighted", "atomblob_ligvdw"):
        return "atomblob"
    if condition == "atomblob_density_gradmag":
        return "atomblob_density"
    if condition == "atomblob_merged_density_gradmag":
        return "atomblob_merged_density"
    if condition in ("roleblob_density_gradmag", "roleblob_density_gradmag_channelvit"):
        return "roleblob_density"
    return condition


def _expected_channels(input_mode: str, with_gradmag: bool, with_diff: bool = False,
                       n_lig: int = 7, n_poc: int = 4) -> int:
    if input_mode == "density":
        n = 1
    elif input_mode in ("atomblob", "atomblob_density"):
        n = (n_lig + n_poc) + (1 if input_mode.endswith("_density") else 0)
    elif input_mode in ("atomblob_merged", "atomblob_merged_density"):
        n = 7 + (1 if input_mode.endswith("_density") else 0)
    elif input_mode in ("roleblob", "roleblob_density"):
        n = 2 + (1 if input_mode.endswith("_density") else 0)
    else:
        raise ValueError(f"unsupported input_mode={input_mode!r}")
    return n + (1 if with_gradmag else 0) + (2 if with_diff else 0)


def infer_feature_spec(condition: str, cfg, atom_source_arg: str = "auto") -> FeatureSpec:
    """Infer PDBbind tensor construction from a pretrained cfg.yaml.

    The condition name remains a result label; cfg.yaml is the source of truth for
    channel layout and ligand radius. This prevents v5 ligvdW encoders from being
    fed uniform-0.5 ligand blobs just because the label lacks "gradmag".
    """
    input_mode = (
        cfg.get("input_mode", None)
        or OmegaConf.select(cfg, "model.input_mode", default=None)
        or _fallback_input_mode(condition)
    )
    input_mode = str(input_mode)
    with_gradmag_cfg = cfg.get("with_gradmag", None)
    if with_gradmag_cfg is None:
        with_gradmag_cfg = OmegaConf.select(cfg, "model.with_gradmag", default=None)
    with_gradmag = bool(
        condition.endswith("gradmag") if with_gradmag_cfg is None else with_gradmag_cfg
    )
    density_input = OmegaConf.select(cfg, "mae.density_input", default=True)
    if density_input is False and input_mode.endswith("_density"):
        input_mode = input_mode[: -len("_density")]
        with_gradmag = False
    struct_input = OmegaConf.select(cfg, "mae.struct_input", default=True)
    if struct_input is False and "density" in input_mode:
        input_mode = "density"
    ligand_radius = float(OmegaConf.select(cfg, "dset.ligand_radius", default=0.5))
    with_diff = bool(OmegaConf.select(cfg, "mae.with_diff", default=False))
    gradmag_source = str(OmegaConf.select(cfg, "mae.gradmag_source", default="density"))
    n_lig = int(OmegaConf.select(cfg, "model.n_channels_ligand", default=7))
    n_poc = int(OmegaConf.select(cfg, "model.n_channels_pocket", default=4))
    ligand_input = OmegaConf.select(cfg, "mae.ligand_input", default=True)
    in_offset = int(n_lig) if (ligand_input is False and input_mode in ("atomblob_density",)) else 0
    expected = _expected_channels(input_mode, with_gradmag, with_diff, n_lig, n_poc)
    needs_density = input_mode in ("density", "atomblob_density", "atomblob_merged_density") \
        or (with_gradmag and gradmag_source != "occupancy") or with_diff
    needs_atoms = input_mode != "density"

    if condition == "atomblob_ligvdw" and atom_source_arg == "default":
        raise ValueError(
            "condition=atomblob_ligvdw requires ligand-vdW atom voxels; "
            "omit --atom_source or pass --atom_source ligvdw"
        )

    if condition == "atomblob_ligvdw":
        atom_source = "ligvdw"
    elif atom_source_arg == "auto":
        atom_source = "ligvdw" if ligand_radius <= 0 else "default"
    else:
        atom_source = atom_source_arg

    return FeatureSpec(
        input_mode=input_mode,
        with_gradmag=with_gradmag,
        ligand_radius=ligand_radius,
        atom_source=atom_source,
        needs_atoms=needs_atoms,
        needs_density=needs_density,
        expected_channels=expected,
        with_diff=with_diff,
        gradmag_source=gradmag_source,
        in_offset=in_offset,
    )


def atom_dir_for(vox_dir: Path, atom_source: str) -> Path:
    if atom_source == "default":
        return vox_dir / "atoms"
    if atom_source == "ligvdw":
        return PDBBIND / "voxels_ligvdw" / "atoms"
    raise ValueError(f"unknown atom_source={atom_source!r}")


def load_voxels_for(
    pid: str,
    condition: str,
    n_in_channels: int,
    atom_dir: Path,
    dens_dir: Path,
    input_mode: str = None,
    with_gradmag: bool = False,
    gradmag_dir: Path = None,
    with_diff: bool = False,
    diff_dir: Path = None,
    dens_pid: str = None,
    gradmag_source: str = "density",
    density_affine: Optional[tuple] = None,
) -> torch.Tensor:
    """Build the (n_in_channels, G, G, G) tensor for one complex.

    dens_pid: when set (density-retrieval experiment), the density-derived
    channels (density, its on-the-fly ‖∇ρ‖, diff) are loaded from THIS donor
    complex instead of `pid`, while the atom channels stay `pid`'s. gradmag is
    still derived from the (donor) density so it stays consistent with it.

    gradmag_source: 'density' → ‖∇ρ‖ from the density crop (default); 'occupancy' → ‖∇a‖
    from the atom-occupancy blobs (per-channel gradient magnitudes summed to one channel),
    matching train_density's occupancy-gradient path. Occupancy needs no density crop.

    density_affine: (a, b) puts the stored density on the encoder's pretraining scale, a·x + b
    (density_match.py); gradmag, derived from it and z-scored per sample, does not change.
    """
    input_mode = input_mode or _fallback_input_mode(condition)
    dpid = dens_pid or pid
    occ_gradmag = with_gradmag and gradmag_source == "occupancy"
    needs_atoms = input_mode != "density"
    needs_density = (input_mode in (
        "density", "atomblob_density", "atomblob_merged_density", "roleblob_density",
    ) or (with_gradmag and not occ_gradmag) or with_diff)

    atoms_t = None
    if needs_atoms:
        atoms = np.load(atom_dir / f"{pid}.npy")
        atoms_t = torch.from_numpy(atoms.astype(np.float32))

    dens_t = None
    if needs_density:
        dens = np.load(dens_dir / f"{dpid}.npy")
        dens_t = torch.from_numpy(dens.astype(np.float32)).unsqueeze(0)
        if density_affine is not None:
            dens_t = dens_t * density_affine[0] + density_affine[1]

    if input_mode == "density":
        x = dens_t
    elif input_mode == "atomblob":
        x = atoms_t
    elif input_mode == "atomblob_density":
        x = torch.cat([atoms_t, dens_t], dim=0)
    elif input_mode == "atomblob_merged":
        merged = atoms_t[:7].clone()
        merged[:4] += atoms_t[7:11]
        x = merged
    elif input_mode == "atomblob_merged_density":
        merged = atoms_t[:7].clone()
        merged[:4] += atoms_t[7:11]
        x = torch.cat([merged, dens_t], dim=0)
    elif input_mode in ("roleblob", "roleblob_density"):
        role = torch.cat([atoms_t[:7].sum(0, keepdim=True),
                          atoms_t[7:11].sum(0, keepdim=True)], dim=0)
        x = role if input_mode == "roleblob" else torch.cat([role, dens_t], dim=0)
    else:
        raise ValueError(f"unknown input_mode={input_mode!r} for condition={condition!r}")

    if with_gradmag:
        if occ_gradmag:
            g = per_sample_zscore(
                gradient_magnitude3d(atoms_t.unsqueeze(0)).sum(dim=1, keepdim=True)).squeeze(0)
        elif gradmag_dir is not None:
            g = torch.from_numpy(np.load(gradmag_dir / f"{dpid}.npy").astype(np.float32)).unsqueeze(0)
        else:
            g = per_sample_zscore(gradient_magnitude3d(dens_t.unsqueeze(0))).squeeze(0)
        x = torch.cat([x, g], dim=0)

    if with_diff:
        diff = np.load(diff_dir / f"{dpid}.npy")
        diff_t = torch.from_numpy(diff.astype(np.float32)).unsqueeze(0)
        diff_g = per_sample_zscore(gradient_magnitude3d(diff_t.unsqueeze(0))).squeeze(0)
        x = torch.cat([x, diff_t, diff_g], dim=0)

    assert x.shape[0] == n_in_channels, (
        f"{condition}: built {x.shape[0]} channels from input_mode={input_mode}, "
        f"with_gradmag={with_gradmag}, but encoder expects {n_in_channels}"
    )
    return x


class _ExtractDataset(Dataset):
    """Per-complex voxel builder for frozen feature extraction.

    Returns (pid, x) so a DataLoader worker pool overlaps disk I/O + voxel
    assembly (np.load + float32 promote + cat + on-the-fly gradmag) with the
    GPU forward of the previous batch. A failed complex is surfaced as
    (pid, None, err) instead of raising, so one bad file doesn't kill the whole
    batch — preserving the old serial loop's per-pid error logging."""

    def __init__(self, pids, condition, n_in, atom_dir, dens_dir,
                 input_mode, with_gradmag, gradmag_dir,
                 with_diff=False, diff_dir=None, dens_pid_map=None,
                 gradmag_source="density", density_affine=None):
        self.pids = list(pids)
        self.condition = condition
        self.n_in = n_in
        self.atom_dir = atom_dir
        self.dens_dir = dens_dir
        self.input_mode = input_mode
        self.with_gradmag = with_gradmag
        self.gradmag_dir = gradmag_dir
        self.with_diff = with_diff
        self.diff_dir = diff_dir
        self.gradmag_source = gradmag_source
        self.density_affine = density_affine
        self.dens_pid_map = dens_pid_map or {}

    def __len__(self) -> int:
        return len(self.pids)

    def __getitem__(self, i: int):
        pid = self.pids[i]
        try:
            x = load_voxels_for(pid, self.condition, self.n_in,
                                self.atom_dir, self.dens_dir,
                                input_mode=self.input_mode,
                                with_gradmag=self.with_gradmag,
                                gradmag_dir=self.gradmag_dir,
                                with_diff=self.with_diff,
                                diff_dir=self.diff_dir,
                                dens_pid=self.dens_pid_map.get(pid),
                                gradmag_source=self.gradmag_source,
                                density_affine=self.density_affine)
            return pid, x, ""
        except Exception as e:
            return pid, None, repr(e)[:160]


def _extract_collate(batch):
    """Drop failed items, stack the survivors. Returns (pids, x|None, errors)."""
    good = [(pid, x) for pid, x, err in batch if x is not None]
    errs = [(pid, err) for pid, x, err in batch if x is None]
    if good:
        pids, xs = zip(*good)
        x = torch.stack(xs, dim=0)
    else:
        pids, x = (), None
    return list(pids), x, errs
