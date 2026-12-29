"""Integrity checks for the fixed PLINDER v2 training corpus."""
import hashlib
import json
import pickle
import random
from zipfile import BadZipFile, is_zipfile

import numpy as np

from .registry import CLEAN, CORPUS


def reusable(root, step):
    if not step.complete(root):
        return False
    try:
        validate(root, step.script)
    except (ValueError, KeyError, EOFError, BadZipFile) as error:
        if step.script == "05_make_boxes.py":
            raise
        print(f"Invalid {step.script} outputs: {error}", flush=True)
        return False
    return True


def recovery_args(root, step):
    if step.script == "04_build_corpus.py" and any((root / CORPUS).glob("box*.dat")):
        raise ValueError("Cannot rebuild a partial manifest under existing density boxes")
    if step.script in ("04_build_corpus.py", "02_make_clean_corpus.py"):
        if any((root / path).exists() for path in step.outputs):
            return ["--force"]
    return []


def check_boxes(directory, expected):
    path = directory / "box116.dat"
    meta = json.loads((directory / "box116_meta.json").read_text())
    if (meta["n"], meta["dtype"], meta["g_box"]) != (expected, "uint8", 116):
        raise ValueError(f"Unexpected PLINDER box layout: {path}")
    if path.stat().st_size != expected * 116**3:
        raise ValueError(f"Truncated or oversized PLINDER box: {path}")
    if meta.get("validated_rows", expected) != expected:
        raise ValueError(f"Incomplete density rows: {path}")
    digest = hashlib.sha256() if "sha256" in meta else None
    with path.open("rb") as stream:
        for start in range(0, expected, 32):
            count = min(32, expected - start)
            rows = np.fromfile(stream, dtype=np.uint8, count=count * 116**3).reshape(count, 116**3)
            if digest is not None:
                digest.update(rows)
            invalid = np.flatnonzero(rows.min(axis=1) == rows.max(axis=1))
            if invalid.size:
                raise ValueError(f"Empty or constant density in {path}, row {start + invalid[0]}")
    if digest is not None and digest.hexdigest() != meta["sha256"]:
        raise ValueError(f"Density box checksum mismatch: {path}")


def check_manifest(manifest, size):
    ids = manifest["pdb_id"]
    if (ids.shape != (size,) or ids.dtype.kind != "U"
            or not np.all(np.char.str_len(ids) == 4) or not np.char.isalnum(ids).all()):
        raise ValueError("Invalid PLINDER pdb_id array")
    for key, shape in (("centroid", (size, 3)), ("R", (size, 3, 3)), ("t", (size, 3))):
        values = manifest[key]
        if values.shape != shape or values.dtype.kind != "f" or not np.isfinite(values).all():
            raise ValueError(f"Invalid PLINDER {key} array")


def check_training_archive(path, pdb_ids):
    import torch

    if not is_zipfile(path):
        raise ValueError(f"Invalid PLINDER training archive: {path}")
    try:
        rows = torch.load(path, map_location="meta", weights_only=True, mmap=True)
        if not isinstance(rows, list):
            raise ValueError("Expected a list of PLINDER tuples")
        for pocket, ligand in rows:
            if pocket["id"] != ligand["id"]:
                raise ValueError("Inconsistent PLINDER pair")
            for obj in (pocket, ligand):
                xyz = obj["coords"]
                if (not torch.is_tensor(xyz) or xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz)
                        or any(obj[k].shape != (len(xyz),) for k in ("atoms_channel", "radius"))):
                    raise ValueError("Invalid PLINDER atom tensors")
        random.Random(1234).shuffle(rows)
        ids = [p["id"].split("/")[-1].split("_")[0].lower()
               for p, ligand in rows[:-100] if ligand["max_len"] <= 30]
        if not np.array_equal(ids, pdb_ids):
            raise ValueError("PLINDER tuple order differs from the manifest")
    except (RuntimeError, TypeError, AttributeError, IndexError, KeyError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Invalid PLINDER training archive: {path}") from exc


def validate(root, script):
    source = root / CORPUS
    clean = root / CLEAN
    if script == "05_make_boxes.py":
        check_boxes(source, 112733)
        return
    directory = clean if script == "02_make_clean_corpus.py" else source
    available = np.load(directory / "train_available.npy")
    expected = 107516 if directory == clean else 112733
    with np.load(directory / "train_manifest.npz") as manifest:
        mask = manifest["ok"]
        if (mask.shape != (112733,) or mask.dtype != np.bool_ or mask.sum() != expected
                or available.dtype != np.bool_ or not np.array_equal(mask, available)):
            raise ValueError(f"Unexpected published PLINDER availability: {directory}")
        check_manifest(manifest, len(mask))
        ids = manifest["pdb_id"]
    recipe = json.loads((directory / "resample.json").read_text())
    if not isinstance(recipe, dict) or not recipe.get("ccp4_dir") or not recipe.get("normalization"):
        raise ValueError(f"Invalid resampling recipe: {directory}")
    if directory == source:
        check_training_archive(source.parent / "data_train_plinder_v2_perelem.pt", ids)
    if directory == clean:
        if not (source / "box116.dat").samefile(clean / "box116.dat"):
            raise ValueError("Clean PLINDER view points at a different density box")
        contract = json.loads((clean / "loader_contract.json").read_text())
        for name, folder in (("source", source), ("filtered", clean)):
            digest = hashlib.sha256((folder / "train_manifest.npz").read_bytes()).hexdigest()
            if digest != contract[f"{name}_manifest_sha256"]:
                raise ValueError(f"Stale PLINDER loader contract for {folder}")
