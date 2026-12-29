"""Frozen-encoder features for every PDBbind complex, one cache per encoder, epoch and readout.

    python -m src.features --condition atomblob_density_gradmag --exp_dir exps/pretrain/<run> --epoch best

main.py runs this once per readout (with PYTHONPATH=task1-affinity_regression, from the repository
root); the output lands in dataset/data/pdbbind/features/ unless --out_dir says otherwise.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import _threads  # noqa: F401  (before numpy and torch: caps their CPU threads)

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import density_match
from .cache import atom_metadata_path, pid_digest, digest, CACHE_METADATA_VERSION, _canonical_path, add_readout_signature, build_cache_signature, clean_tag, feature_filename
from .encoder import checkpoint_path, POOLS, cfg_n_groups, check_layer, encode_pooled, load_encoder, octahedral_ops, readout_feature_dim, resolve_epoch, resolve_exp
from .paths import FEATURES, PDBBIND
from .voxels import VOXELS, _ExtractDataset, _extract_collate, atom_dir_for, infer_feature_spec, voxel_dir_for


def _epoch_arg(value: str):
    """argparse type for --epoch: an integer, or `best`."""
    return value if value == "best" else int(value)


def shuffled_density_map(pids: list[str], seed: int) -> dict:
    """{pid: donor_pid} where donor != pid: a seeded random cycle through the pool.

    A permutation would leave about one complex with its own density; walking one cycle
    (pid k of the shuffled order takes the density of pid k+1, the last takes the first's)
    leaves none, and is reproducible from the seed and the pid order alone.
    """
    if len(pids) < 2:
        raise SystemExit(f"--shuffle_density needs at least two complexes, got {len(pids)}")
    order = np.random.RandomState(int(seed)).permutation(len(pids))
    return {pids[order[k]]: pids[order[(k + 1) % len(order)]] for k in range(len(order))}


def run_features(args: argparse.Namespace, *, inputs_only=False):
    out_dir = Path(args.out_dir)
    exp_dir = Path(args.exp_dir) if getattr(args, "exp_dir", None) else \
        resolve_exp(args.condition, args.voxel_version)
    args.epoch = resolve_epoch(exp_dir, args.epoch)
    cfg = OmegaConf.load(exp_dir / "cfg.yaml")
    spec = infer_feature_spec(args.condition, cfg, args.atom_source)
    ro_pool = getattr(args, "pool", "mean")
    ro_layer = check_layer(int(getattr(args, "layer", 0) or 0), int(cfg.model.depth))
    if ro_pool.startswith("group") and cfg_n_groups(cfg) < 2:
        raise SystemExit(f"--pool {ro_pool} needs a channel-group (ChannelViT) encoder; this one is fused")
    if ro_pool == "cls_concat" and ro_layer:
        raise SystemExit("--pool cls_concat reads the last layer only; drop --layer")
    out_path = out_dir / feature_filename(
        args.condition, args.epoch, args.voxel_version, getattr(args, "tag", None), ro_pool, ro_layer
    )

    vox_dir  = voxel_dir_for(args.voxel_version)
    atom_dir = Path(args.atom_dir) if getattr(args, "atom_dir", None) \
        else atom_dir_for(vox_dir, spec.atom_source)
    dens_dir = vox_dir / "density"
    gradmag_dir = None
    if getattr(args, "noise_voxels_dir", None):
        _nd = Path(args.noise_voxels_dir)
        dens_dir = _nd / "density"
        gradmag_dir = _nd / "gradmag"
    if getattr(args, "dens_dir", None):
        dens_dir = Path(args.dens_dir)
    diff_dir = None
    if spec.with_diff:
        diff_dir = Path(args.diff_voxel_dir) if getattr(args, "diff_voxel_dir", None) \
            else vox_dir.parent / "voxels_v5_diff" / "density"
    avail_csv = vox_dir / "availability.csv"
    if not avail_csv.exists():
        avail_csv = PDBBIND / "voxels" / "availability.csv"

    inputs = [exp_dir / "cfg.yaml", checkpoint_path(exp_dir, args.epoch), avail_csv]
    avail = pd.read_csv(avail_csv, dtype={"pdb_id": str})
    eligible = avail["has_atoms"].copy()
    if spec.needs_atoms:
        inputs.append(atom_metadata_path(atom_dir))
    if spec.needs_density:
        stats = dens_dir.parent / "stats.json"
        inputs.append(stats)
        eligible &= avail["has_density"]
        crops = json.loads(stats.read_text()).get("crop_ids")
        if crops is not None:
            eligible &= avail["pdb_id"].isin(crops)
    pids = avail.loc[eligible, "pdb_id"].tolist()
    if args.max_complexes:
        pids = pids[:args.max_complexes]
    if not pids or len(set(pids)) != len(pids):
        raise ValueError(f"Empty or duplicate feature IDs in {avail_csv}")
    if getattr(args, "density_remap", None):
        inputs.append(Path(args.density_remap))
    options = {k: v for k, v in vars(args).items()
               if k not in {"device", "num_workers", "batch_size", "out_dir", "exp_dir", "tag"}}
    provenance = {"options": options, "pid_digest": pid_digest(pids),
                  "files": {str(f.resolve()): digest(f) for f in inputs}}
    match = None
    if spec.needs_density:
        match = density_match.plan(cfg, vox_dir / "stats.json",
                                   overridden=bool(args.noise_voxels_dir or args.dens_dir),
                                   disabled=args.no_density_match)
    provenance["density_match"] = match
    if inputs_only:
        return provenance
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PDBbind frozen-encoder features ===")
    print(f"  condition      : {args.condition}")
    print(f"  epoch          : {args.epoch}")
    print(f"  voxel_version  : {args.voxel_version}")
    print(f"  feature_tag    : {getattr(args, 'tag', None)}")
    print(f"  voxel_dir      : {vox_dir}")
    print(f"  exp_dir        : {exp_dir}")
    print(f"  input_mode     : {spec.input_mode}")
    print(f"  with_gradmag   : {spec.with_gradmag}")
    print(f"  ligand_radius  : {spec.ligand_radius}")
    print(f"  atom_source    : {spec.atom_source} ({atom_dir})")
    print(f"  dens_dir       : {dens_dir}")
    if spec.with_diff:
        print("  with_diff      : True  (mFo-DFc +2ch)")
        print(f"  diff_dir       : {diff_dir}")
    print(f"  device         : {args.device}")
    print(f"  batch_size     : {args.batch_size}")
    print(f"  readout        : {ro_pool} @ {'last layer' if not ro_layer else f'block {ro_layer}'}")
    print(f"  out            : {out_path}")

    if getattr(args, "exp_dir", None) and not clean_tag(getattr(args, "tag", None)):
        print("\n  [warn] --exp_dir without --tag writes to the shared condition cache path.")
        print("  [warn] Add --tag to keep multiple same-condition checkpoints side-by-side.")

    encoder = load_encoder(exp_dir, args.epoch, args.device, cfg=cfg)
    n_in = encoder.n_in_channels
    if n_in != spec.expected_channels - spec.in_offset:
        raise RuntimeError(
            f"cfg-derived layout builds {spec.expected_channels} channels "
            f"(−{spec.in_offset} ligand-drop → {spec.expected_channels - spec.in_offset} fed to encoder; "
            f"input_mode={spec.input_mode}, with_gradmag={spec.with_gradmag}) "
            f"but encoder.n_in_channels={n_in}"
        )
    feature_dim = readout_feature_dim(ro_pool, encoder.dim, encoder.n_groups)
    cache_signature = add_readout_signature(build_cache_signature(
        condition=args.condition,
        epoch=args.epoch,
        voxel_version=args.voxel_version,
        exp_dir=exp_dir,
        spec=spec,
        n_in_channels=n_in,
        feature_dim=feature_dim,
        atom_dir=atom_dir,
        dens_dir=dens_dir,
        require_density_stats=True,
    ), ro_pool, ro_layer)
    if cache_signature["density_stats"] is not None:
        ds = cache_signature["density_stats"]
        print(f"  density_stats  : {ds.get('stats_path')} "
              f"(source={ds.get('stats_source', 'n/a')}, present={ds.get('present')})")
    if match:
        print("  density_match  : " + (f"x * {match['scale']:.6f} + {match['shift']:+.6f}, "
                                        if match["applied"] else "none, ") + match["reason"])

    print(f"  complexes  : {len(pids):,}")

    features: dict[str, torch.Tensor] = {}
    n_err = 0
    err_log: list[tuple[str, str]] = []

    on_cuda = str(args.device).startswith("cuda")
    num_workers = getattr(args, "num_workers", 8)
    dens_pid_map = {}
    if getattr(args, "density_remap", None):
        with open(args.density_remap) as _f:
            raw_map = json.load(_f)
        pool_set = set(pids)
        dens_pid_map = {k.lower(): v.lower() for k, v in raw_map.items()
                        if k.lower() in pool_set and v.lower() in pool_set}
        print(f"  density_remap  : {args.density_remap}")
        print(f"                   {len(dens_pid_map)}/{len(raw_map)} entries active "
              f"(pid & donor both in pool); density/gradmag loaded from donor")
        cache_signature["density_remap"] = {"map": _canonical_path(args.density_remap),
                                            "n": len(dens_pid_map)}
    if getattr(args, "shuffle_density", None) is not None:
        if not spec.needs_density:
            raise SystemExit(f"--shuffle_density needs a density-using condition; "
                             f"{args.condition} has no density channel")
        if dens_pid_map:
            raise SystemExit("--shuffle_density and --density_remap both pick the donor density; use one")
        if getattr(args, "mask_density", False):
            raise SystemExit("--shuffle_density and --mask_density contradict each other "
                             "(shuffled channels would then be zeroed); use one")
        dens_pid_map = shuffled_density_map(pids, args.shuffle_density)
        shown_pairs = ", ".join(f"{p}←{d}" for p, d in list(dens_pid_map.items())[:3])
        print(f"  shuffle_density: seed {args.shuffle_density}, one cycle over all {len(dens_pid_map)} "
              f"complexes; no complex keeps its own density/gradmag ({shown_pairs}, ...)")
        cache_signature["density_shuffle"] = {"seed": int(args.shuffle_density), "kind": "cycle",
                                              "n": len(dens_pid_map)}
    if getattr(args, "mask_density", False):
        cache_signature["mask_density"] = True
    ds = _ExtractDataset(pids, args.condition, spec.expected_channels, atom_dir, dens_dir,
                         spec.input_mode, spec.with_gradmag, gradmag_dir,
                         with_diff=spec.with_diff, diff_dir=diff_dir,
                         dens_pid_map=dens_pid_map,
                         gradmag_source=spec.gradmag_source,
                         density_affine=(match["scale"], match["shift"]) if match and match["applied"] else None)
    pin = on_cuda and num_workers > 0
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
        collate_fn=_extract_collate,
    )

    n_tta = int(getattr(args, "tta_rot", 0) or 0)
    tta_ops = octahedral_ops()[:n_tta] if n_tta > 1 else None
    if tta_ops:
        print(f"  tta_rot        : {len(tta_ops)} cube rotations (feature-level averaging)")

    _n_atom_ch = spec.expected_channels - (
        (1 if spec.input_mode.endswith("_density") else 0)
        + (1 if spec.with_gradmag else 0)
        + (2 if getattr(spec, "with_diff", False) else 0))
    if getattr(args, "mask_density", False):
        print(f"  mask_density   : zeroing input channels [{_n_atom_ch}:] (density-derived) "
              f"→ no-density inference; encoder sees {_n_atom_ch} atom channels only")

    feat_chunks: list[torch.Tensor] = []
    ordered_pids: list[str] = []
    pbar = tqdm(loader, unit="batch", desc=f"encode {args.condition}")
    for batch_pids, x, errs in pbar:
        for pid, msg in errs:
            err_log.append((pid, msg))
            n_err += 1
        if x is None:
            continue
        x = x.to(args.device, non_blocking=on_cuda)
        if getattr(args, "mask_density", False):
            x[:, _n_atom_ch:] = 0.0
        x_enc = x[:, spec.in_offset:] if spec.in_offset else x
        feat_chunks.append(encode_pooled(encoder, x_enc, tta_ops, ro_pool, ro_layer))
        ordered_pids.extend(batch_pids)
        pbar.set_postfix(saved=len(ordered_pids), err=n_err, refresh=False)

    if feat_chunks:
        all_feats = torch.cat(feat_chunks, dim=0).cpu()
        for pid, vec in zip(ordered_pids, all_feats):
            features[pid] = vec.contiguous().clone()

    if err_log:
        err_path = out_dir / f"{out_path.stem}_errors.txt"
        err_path.write_text("\n".join(f"{p}\t{m}" for p, m in err_log) + "\n")
        print(f"  errors   : {n_err:,}  →  {err_path}")
    if err_log or pid_digest(features) != provenance["pid_digest"]:
        raise ValueError(f"Incomplete extraction for {out_path}: {len(features)}/{len(pids)} features")
    if out_path.is_symlink():
        out_path.unlink()
    torch.save({
        "metadata_version": CACHE_METADATA_VERSION,
        "cache_signature": cache_signature,
        "inputs": provenance,
        "condition": args.condition,
        "epoch":     args.epoch,
        "n_in_channels": n_in,
        "feature_dim": feature_dim,
        "readout": {"pool": ro_pool, "layer": ro_layer},
        "exp_dir": cache_signature["exp_dir"],
        "voxel_version": args.voxel_version,
        "input_mode": spec.input_mode,
        "with_gradmag": spec.with_gradmag,
        "ligand_radius": spec.ligand_radius,
        "atom_source": spec.atom_source,
        "atom_dir": cache_signature["atom_dir"],
        "dens_dir": cache_signature["dens_dir"],
        "density_match": match,
        "density_shuffle": cache_signature.get("density_shuffle"),
        "mask_density": cache_signature.get("mask_density", False),
        "features":  features,
    }, out_path)
    print(f"\n  saved {len(features):,} features → {out_path}  "
          f"({out_path.stat().st_size/1e6:.1f} MB)")


_CONDITION_CHOICES = ["atomblob", "atomblob_ligvdw", "atomblob_density", "atomblob_weighted",
                      "atomblob_merged_density", "atomblob_merged_density_gradmag",
                      "atomblob_density_gradmag", "density_gradmag",
                      "roleblob_density_gradmag", "roleblob_density_gradmag_channelvit"]


def build_parser() -> argparse.ArgumentParser:
    pf = argparse.ArgumentParser(
        prog="python -m src.features",
        description="Extract frozen-encoder features for PDBbind refined complexes",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    pf.add_argument("--condition", choices=_CONDITION_CHOICES, required=True)
    pf.add_argument("--epoch",      type=_epoch_arg, default="best",
                    help="Checkpoint epoch, or best = the trainer's best-validation checkpoint")
    pf.add_argument("--batch_size", type=int, default=48,
                    help="Frozen-encoder forward batch. Result-neutral (LayerNorm-only "
                         "encoder + per-sample mean-pool → identical features at any batch); "
                         "purely a throughput/VRAM knob. Raise freely if VRAM allows.")
    pf.add_argument("--num_workers", type=int, default=8,
                    help="DataLoader workers for voxel assembly (np.load + cat + gradmag). "
                         "Overlaps disk I/O with the GPU forward; 0 = synchronous.")
    pf.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    pf.add_argument("--out_dir",    default=str(FEATURES))
    pf.add_argument("--max_complexes", type=int, default=0,
                    help="Limit to first N (0 = all). Smoke testing.")
    pf.add_argument("--atom_source", choices=["auto", "default", "ligvdw"], default="auto",
                    help="PDBbind atom voxel source. auto follows cfg.dset.ligand_radius "
                         "(<=0 uses voxels_ligvdw/atoms); default uses the version "
                         "dir's atoms symlink; ligvdw forces voxels_ligvdw/atoms.")
    pf.add_argument("--exp_dir", default=None,
                    help="Override the encoder exp dir (default: resolve from "
                         "condition via EXPS/EXPS_OVERRIDE). Lets "
                         "multiple same-condition runs be probed against their own "
                         "checkpoints in an auto-research loop.")
    pf.add_argument("--tag", default=None,
                    help="Optional feature-cache label appended after the version token, "
                         "e.g. --tag 260608_w1 -> atomblob_density_gradmag_e99_v5_260608_w1.pt. "
                         "Use with --exp_dir when comparing same-condition checkpoints.")
    pf.add_argument("--noise_voxels_dir", default=None,
                    help="Density-ablation control: read density+gradmag from this dir's "
                         "density/ and gradmag/ subdirs (matched noise) instead of the real "
                         "voxels. Atoms still come from the real atom_dir.")
    pf.add_argument("--diff_voxel_dir", default=None,
                    help="mFo-DFc difference-map crop dir (contains {pid}.npy). Only used "
                         "when the encoder cfg has mae.with_diff=true (15-ch [7,4,2,2]). "
                         "Default: voxels_v5_diff/density next to the density voxel dir.")
    pf.add_argument("--atom_dir", default=None,
                    help="Override the atom-voxel dir (contains {pid}.npy). Use for encoders "
                         "with a non-default ligand layout, e.g. voxels_atomblob8/atoms for "
                         "atomblob8 (8 lig + 4 poc = 12 atom ch). Default: version's atoms.")
    pf.add_argument("--dens_dir", default=None,
                    help="Override just the density-crop dir (gradmag still derived on-the-fly). "
                         "Use to feed RAW un-normalized density (voxels_v5_raw/density) to a "
                         "raw-density-trained encoder.")
    pf.add_argument("--tta_rot", type=int, default=0,
                    help="Test-time rotation averaging: average the pooled feature over the "
                         "first N of the 24 proper cube rotations (exact permute+flip, no "
                         "interpolation; all 13 channels are scalar fields so rotation is exact). "
                         "0/1 = off (single forward, bit-identical to the untouched path). Use "
                         "24 for the full octahedral group. Pair with --tag to keep the cache "
                         "separate, e.g. --tta_rot 24 --tag tta24.")
    pf.add_argument("--pool", choices=POOLS + ["cls_concat"],
                    default="mean",
                    help="Feature readout. mean (default) = mean-pool patch tokens (B,D), "
                         "bit-identical to the untouched path. cls_concat = ChA-MAE hybrid "
                         "concat(mean-pool patches, CLS/memory token) (B,(1+l)D); requires the "
                         "encoder to have n_memory_tokens>0 (e.g. the 260908_cls_100m_v2 run). "
                         "groupstats = [mean, std over all tokens, per-channel-group std] "
                         "(B,(2+nG)D) for ChannelViT encoders; pair with --layer. "
                         "A non-default readout adds e.g. _groupstats-L7 to the cache name.")
    pf.add_argument("--layer", type=int, default=0,
                    help="Read the tokens after this transformer block (1-indexed; 0 = last "
                         "block, post-norm, as before). Intermediate blocks have no final norm.")
    pf.add_argument("--mask_density", action="store_true",
                    help="Zero the density-derived input channels (density+gradmag[+diff]) at "
                         "extraction → simulates REAL inference where no crystal structure / X-ray "
                         "electron density is available (the encoder sees atoms only). Use to measure "
                         "no-density performance; pair with a density-dropout-trained encoder "
                         "(mae.modal_mask_prob>0) for graceful degradation. Tag the cache separately.")
    pf.add_argument("--no_density_match", action="store_true",
                    help="feed the density at the stored (CrossDocked) scale instead of mapping it to the "
                         "statistics the encoder was pretrained with (density_match.py)")
    pf.add_argument("--density_remap", default=None,
                    help="JSON {pid: donor_pid}: load the density-derived channels "
                         "(density+gradmag[+diff]) from donor_pid (a same-pocket TRAIN complex) "
                         "while keeping pid's atom channels — the 'reuse same-pocket training "
                         "electron density' experiment. pids absent from the map keep their own "
                         "density. Tag the "
                         "cache separately (e.g. --tag clu60swap).")
    pf.add_argument("--shuffle_density", type=int, default=None, metavar="SEED",
                    help="Density-permutation control: give every complex ANOTHER complex's "
                         "density-derived channels (density+gradmag[+diff]) while keeping its own "
                         "atoms — a seeded random cycle over the whole pool, so no complex keeps its "
                         "own map and the pairing is reproducible from the seed. Separates 'the "
                         "encoder reads THIS pocket's experimental density' from 'the density "
                         "channels only supply the generic statistics of an X-ray map'. Compare "
                         "against the untouched cache and against --mask_density (zeroed instead of "
                         "mismatched). Tag the cache separately (e.g. --tag shufdens0).")
    return pf


def main() -> None:
    args = build_parser().parse_args()
    args.voxel_version = VOXELS
    run_features(args)


if __name__ == "__main__":
    main()
