"""Feature-cache names and the signature stored in each cache.

A cache is dataset/data/pdbbind/features/{condition}_e{epoch}_v5_{tag}{readout}.pt; its signature
records the encoder, checkpoint, voxel directories and their metadata, so a cache can be matched to
the inputs that built it.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .paths import REPO

if TYPE_CHECKING:
    from .voxels import FeatureSpec


def digest(path: Path) -> str:
    stat = path.stat()
    return _digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=128)
def _digest(path, *identity):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def clean_tag(tag: Optional[str]) -> str:
    """Sanitize a free-form run label for use in artifact filenames."""
    if not tag:
        return ""
    return "_".join(str(tag).split()).strip("_")


def feature_suffix(version: str, *, tag: Optional[str] = None) -> str:
    """Filename suffix for feature caches: density version plus optional run tag."""
    parts: list[str] = [version]
    clean = clean_tag(tag)
    if clean:
        parts.append(clean)
    return ("_" + "_".join(parts)) if parts else ""


def readout_suffix(pool: str = "mean", layer: int = 0) -> str:
    """Feature-cache name token for a non-default readout, e.g. _groupstats-L7. The default
    readout (mean over last-layer tokens) adds nothing."""
    if pool == "mean" and not layer:
        return ""
    return f"_{pool}" + (f"-L{layer}" if layer else "")


def feature_filename(condition, epoch, version, tag, pool="mean", layer=0) -> str:
    """Use the same artifact key for extraction, evaluation and dry runs."""
    suffix = feature_suffix(version, tag=tag) + readout_suffix(pool, layer)
    return f"{condition}_e{epoch}{suffix}.pt"


CACHE_METADATA_VERSION = 2
EXPECTED_VOXELIZE_METADATA_VERSION = 2
EXPECTED_CENTER_SOURCE = "ligand_sdf_all_non_h_geometric_centroid"
_PATH_SIGNATURE_KEYS = {
    "exp_dir",
    "atom_dir",
    "dens_dir",
    "stats_path",
    "reference_stats_json",
    "metadata_path",
    "index_csv",
    "struct_dir",
    "ccp4_dir",
}
_ATOM_METADATA_KEYS = (
    "metadata_version",
    "kind",
    "center_source",
    "grid_dim",
    "resolution",
    "cubes_around",
    "ligand_channels",
    "pocket_channels",
    "element_filter",
    "ligand_vdw",
    "ligand_radius",
    "pocket_radius",
    "density_enabled",
    "density_mode",
    "index_csv",
    "struct_dir",
    "ccp4_dir",
)
_DENSITY_STAT_KEYS = (
    "metadata_version",
    "center_source",
    "grid_dim",
    "resolution",
    "element_filter",
    "scheme",
    "formula",
    "stats_source",
    "reference_stats_json",
    "arcsinh_scale",
    "mu",
    "sigma",
    "max_abs",
    "clip_lo_raw",
    "clip_hi_raw",
    "mu_clip",
    "sigma_clip",
    "mu_a",
    "sigma_a",
    "pdbbind_fit_mu_a",
    "pdbbind_fit_sigma_a",
    "n_crops",
    "n_voxels_total",
    "raw_min",
    "raw_max",
)


_MOVED = (("/pretrain/exps/", "/exps/pretrain/"), ("/voxbind/dataset/", "/dataset/"), ("/voxbind/exps/", "/exps/pretrain/"),
          ("/voxbind/model_zoo/", "/model/"), ("/model_zoo/", "/model/"))


def _canonical_path(path, base: Optional[Path] = None) -> Optional[str]:
    """Absolute, resolved spelling of path; a relative path is taken against base (else the cwd)."""
    if path in (None, ""):
        return None
    p = Path(path).expanduser()
    if base is not None and not p.is_absolute():
        p = base / p
    out = str(p.resolve())
    for old, new in _MOVED:
        out = out.replace(old, new)
    return out


def atom_metadata_path(atom_dir: Path) -> Path:
    folder = atom_dir.resolve().parent
    metadata = folder / "metadata.json"
    if folder.name == "voxels_v5" and not metadata.is_file():
        return folder.parent / "voxels/metadata.json"
    return metadata


def pid_digest(pids):
    return hashlib.sha256(json.dumps(sorted(pids)).encode()).hexdigest()


def atom_voxel_metadata(atom_dir: Path) -> dict:
    """Comparable metadata snapshot for a PDBbind atom voxel cache."""
    meta_path = atom_metadata_path(atom_dir)
    meta = {
        "metadata_path": _canonical_path(meta_path),
        "present": meta_path.exists(),
    }
    if not meta_path.exists():
        return meta

    raw = json.loads(meta_path.read_text())
    for key in _ATOM_METADATA_KEYS:
        if key not in raw:
            continue
        value = raw[key]
        if key in _PATH_SIGNATURE_KEYS and value is not None:
            value = _canonical_path(value, base=REPO)
        meta[key] = value
    return meta


def density_stats_metadata(voxel_version: str, dens_dir: Path) -> Optional[dict]:
    """Small, comparable metadata snapshot for density-normalised voxel dirs."""
    stats_path = dens_dir.parent / "stats.json"
    meta = {
        "voxel_version": voxel_version,
        "stats_path": _canonical_path(stats_path),
        "present": stats_path.exists(),
    }
    if not stats_path.exists():
        return meta

    stats = json.loads(stats_path.read_text())
    for key in _DENSITY_STAT_KEYS:
        if key not in stats:
            continue
        value = stats[key]
        if key in _PATH_SIGNATURE_KEYS and value is not None:
            value = _canonical_path(value, base=REPO)
        meta[key] = value
    return meta


def build_cache_signature(
    *,
    condition: str,
    epoch: int,
    voxel_version: str,
    exp_dir: Path,
    spec: FeatureSpec,
    n_in_channels: int,
    feature_dim: int,
    atom_dir: Path,
    dens_dir: Path,
    require_density_stats: bool,
) -> dict:
    atom_metadata = atom_voxel_metadata(atom_dir) if spec.needs_atoms else None
    if spec.needs_atoms and not (atom_metadata and atom_metadata.get("present")):
        raise FileNotFoundError(
            f"missing atom voxel metadata: {atom_metadata_path(atom_dir)}"
        )
    if atom_metadata and atom_metadata.get("present"):
        if atom_metadata.get("metadata_version") != EXPECTED_VOXELIZE_METADATA_VERSION:
            raise ValueError(
                f"atom voxel metadata_version={atom_metadata.get('metadata_version')!r}; "
                f"expected {EXPECTED_VOXELIZE_METADATA_VERSION}"
            )
        if atom_metadata.get("center_source") != EXPECTED_CENTER_SOURCE:
            raise ValueError(
                f"atom voxel center_source={atom_metadata.get('center_source')!r}; "
                f"expected {EXPECTED_CENTER_SOURCE!r}"
            )
        if spec.atom_source == "ligvdw" and atom_metadata.get("ligand_vdw") is not True:
            raise ValueError(f"{atom_dir} is not a ligand-vdW atom cache")
        if spec.atom_source == "default" and atom_metadata.get("ligand_vdw") is not False:
            raise ValueError(f"{atom_dir} is not a default ligand-radius atom cache")

    density_stats = density_stats_metadata(voxel_version, dens_dir) if spec.needs_density else None
    if require_density_stats and spec.needs_density \
            and not (density_stats and density_stats.get("present")):
        raise FileNotFoundError(
            f"missing density stats for {voxel_version}: {dens_dir.parent / 'stats.json'}"
        )
    if density_stats and density_stats.get("present"):
        if density_stats.get("metadata_version") != EXPECTED_VOXELIZE_METADATA_VERSION:
            raise ValueError(
                f"density stats metadata_version={density_stats.get('metadata_version')!r}; "
                f"expected {EXPECTED_VOXELIZE_METADATA_VERSION}"
            )
        if density_stats.get("center_source") != EXPECTED_CENTER_SOURCE:
            raise ValueError(
                f"density stats center_source={density_stats.get('center_source')!r}; "
                f"expected {EXPECTED_CENTER_SOURCE!r}"
            )
        if atom_metadata and atom_metadata.get("present"):
            atom_filter = atom_metadata.get("element_filter")
            density_filter = density_stats.get("element_filter")
            def _norm(x):
                return "all" if x in (None, "none", "all", "") else x

            if _norm(atom_filter) != _norm(density_filter):
                raise ValueError(
                    f"atom element_filter={atom_filter!r} but density element_filter={density_filter!r}"
                )

    return {
        "metadata_version": CACHE_METADATA_VERSION,
        "condition": condition,
        "epoch": int(epoch),
        "voxel_version": voxel_version,
        "exp_dir": _canonical_path(exp_dir),
        "input_mode": spec.input_mode,
        "with_gradmag": bool(spec.with_gradmag),
        "ligand_radius": float(spec.ligand_radius),
        "atom_source": spec.atom_source,
        "n_in_channels": int(n_in_channels),
        "feature_dim": int(feature_dim),
        "needs_atoms": bool(spec.needs_atoms),
        "needs_density": bool(spec.needs_density),
        "atom_dir": _canonical_path(atom_dir),
        "atom_metadata": atom_metadata,
        "dens_dir": _canonical_path(dens_dir) if spec.needs_density else None,
        "density_stats": density_stats,
    }


def add_readout_signature(sig: dict, pool: str, layer: int) -> dict:
    """Record a non-default readout in the cache signature (default caches stay unchanged)."""
    if pool != "mean" or layer:
        sig["readout"] = {"pool": pool, "layer": int(layer)}
    return sig
