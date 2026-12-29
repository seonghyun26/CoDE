"""Check dataset inventories before skipping a downstream build."""
import csv
import hashlib
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np


def present(path):
    return path.is_file() and path.stat().st_size > 0


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def valid_voxel(path, channels=None):
    if not present(path):
        return False
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = ((channels,) if channels else ()) + (64, 64, 64)
        return isinstance(array, np.ndarray) and array.shape == shape and array.dtype == np.float16
    except (OSError, ValueError, EOFError):
        return False


def map_inventory(folder, ids):
    digest = hashlib.sha256()
    for pid in sorted(ids):
        stat = (folder / f"{pid}.ccp4").stat()
        if not stat.st_size:
            raise ValueError(f"Empty density map for {pid}")
        digest.update(f"{pid}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def link_atoms(source, target):
    with TemporaryDirectory(dir=target) as tmp:
        for src in source.glob("*.npy"):
            dst = target / src.name
            if dst.exists() and dst.samefile(src):
                continue
            pending = Path(tmp) / src.name
            os.link(src, pending)
            pending.replace(dst)


def pdbbind(folder, args):
    expected = {r["pdb_id"] for r in records(folder / "index.csv") if r["has_struct"] == "True"}
    if args[0] == "poolnorm":
        out = folder / "voxels_v5"
        stats = json.loads((out / "stats.json").read_text())
        ids = stats["crop_ids"]
        eligible = {pid for pid in expected if (folder / "ccp4" / f"{pid}.ccp4").is_file()}
        cache = folder / "eds_cache.json"
        if cache.exists():
            probes = json.loads(cache.read_text())
            for pid in expected - eligible:
                if pid not in probes or probes[pid].get("note") or probes[pid].get("has_density") is not False:
                    return False
        skipped = set(stats["skipped_ids"])
        return (set(ids).isdisjoint(skipped) and set(ids) | skipped == eligible
                and stats.get("map_inventory") == map_inventory(folder / "ccp4", eligible)
                and stats["stats_source"] == "reference" and stats["element_filter"] == "all"
                and len(set(ids)) == stats["n_crops"] > 0
                and all((out / "atoms" / f"{pid}.npy").samefile(folder / "voxels/atoms" / f"{pid}.npy")
                        for pid in ids)
                and all(valid_voxel(out / kind / f"{pid}.npy", 11 if kind == "atoms" else None)
                        for pid in ids for kind in ("atoms", "density")))
    vdw = "--ligand_vdw" in args
    out = folder / ("voxels_ligvdw" if vdw else "voxels")
    meta = json.loads((out / "metadata.json").read_text())
    if meta["ligand_vdw"] is not vdw or meta["element_filter"] != "all":
        return False
    rows = records(out / "availability.csv")
    if not expected or len(rows) != len(expected) or {r["pdb_id"] for r in rows} != expected:
        return False
    for row in rows:
        if row["filtered"] == "True":
            continue
        if not vdw and row["has_density"] == "False" and present(folder / "ccp4" / (row["pdb_id"] + ".ccp4")):
            return False
        for kind in ("atoms", "density"):
            if kind == "density" and (vdw or row["has_density"] == "False"):
                continue
            if row["has_" + kind] != "True" or not valid_voxel(
                    out / kind / (row["pdb_id"] + ".npy"), 11 if kind == "atoms" else None):
                return False
    return True


ALIGNMENT = dict(chain_select="density", min_atoms=30, min_density=0.5, max_rmsd=10.0, limit=0, max_len=30)


def alignment_key(data, maps, structures, pockets, options):
    digest = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for name in ("data_train.pt", "data_test.pt"):
        path = data / name
        if path.is_file():
            digest.update(name.encode())
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    for folder, pattern in ((maps, "*.ccp4"), (structures, "*.pdb"), (pockets, "*/*.pdb")):
        for path in sorted(folder.glob(pattern)):
            stat = path.stat()
            digest.update(f"{path.relative_to(folder)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def pending_downloads(data):
    for name, ext in (("ccp4", ".ccp4"), ("pdb", ".pdb")):
        folder = data / name
        log = folder / "download_failures.txt"
        if log.exists():
            for line in log.read_text().splitlines():
                pid, _, error = line.partition("\t")
                if error != "404" and not present(folder / (pid + ext)):
                    return True
    return False


def crossdocked(data):
    if pending_downloads(data):
        return False
    folder = data / "pretrain/xray_crops_aligned_v5"
    stats = json.loads((folder / "stats.json").read_text())
    if not present(data / "split_by_name.pt") or stats["splits"] != ["train", "test"]:
        return False
    if stats["arcsinh_scale"] != 0.5 or stats["alignment_key"] != alignment_key(
            data, data / "ccp4", data / "pdb", data / "crossdocked_pocket10", ALIGNMENT):
        return False
    if not np.isfinite([stats["mu_a"], stats["sigma_a"]]).all() or stats["sigma_a"] <= 0:
        return False
    for split, size in (("train", 99981 - 100), ("test", 100)):
        mask = np.load(folder / f"{split}_available.npy")
        if (not present(data / f"data_{split}.pt") or mask.shape != (size,) or mask.dtype != np.bool_
                or not mask.any() or stats["per_split"][split]["n_voxels"] != mask.sum() * 64**3):
            return False
        for i in np.flatnonzero(mask):
            crop = np.load(folder / split / f"{i:06d}.npy")
            if (not isinstance(crop, np.ndarray) or crop.shape != (64, 64, 64)
                    or crop.dtype != np.float16 or not np.isfinite(crop).all() or crop.min() == crop.max()):
                return False
    return True


def complete(root: Path, step):
    data = root / "dataset/data"
    try:
        if step.script == "01b_pdbbind_preprocess.py":
            return pdbbind(data / "pdbbind", step.args)
        if step.script == "00b_density_preprocess.py":
            return crossdocked(data)
        return step.complete(root)
    except (OSError, KeyError, ValueError, TypeError, EOFError):
        return False
