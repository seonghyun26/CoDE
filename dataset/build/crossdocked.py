"""Validate the published split and the exact ordered training and test inventories."""
import hashlib
from pathlib import Path

import torch

SPLIT_SHA256 = "7ba210bc9b8a89034b8e189f26dd055141b0cbcc7aab66898d68e84140ad6e3b"
EMPTY_TRAIN_POCKETS = frozenset({
    1436, 2712, 4425, 5669, 12654, 28956, 29912, 45443, 53337, 56463,
    56963, 59430, 69361, 73957, 74665, 88426, 89446, 90722, 90737,
})


def read_split(path: Path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SPLIT_SHA256:
        raise ValueError(f"Unexpected CrossDocked split at {path}")
    return torch.load(path, weights_only=True)


def check_pockets(directory, split):
    for key in ("train", "test"):
        for pair in split[key]:
            for name in pair:
                path = directory / name
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f"Incomplete CrossDocked archive: missing or empty {path}")


def check_pairs(key, rows, split):
    excluded = EMPTY_TRAIN_POCKETS if key == "train" else ()
    expected = [tuple(pair) for i, pair in enumerate(split[key]) if i not in excluded]
    actual = [(pocket["id"], ligand["id"]) for pocket, ligand in rows]
    if actual != expected:
        raise ValueError(f"CrossDocked {key} tuple IDs or order differ from the verified split "
                         f"({len(actual)} rows, expected {len(expected)}). Check data_{key}.pt.")


def check_file(path, key, split):
    check_pairs(key, torch.load(path, map_location="meta", weights_only=True), split)


RECEPTOR_URL = ("https://huggingface.co/datasets/GlowBond/CrossDocked2020/resolve/"
                "c99545bed65719f1e752e7cfa419b771a224a015/test_set.zip")
RECEPTOR_ZIP_SHA256 = "e89c5890cb9ac49991854fbed900a2ec99ff49a34c9b7d22923f7e63da4f24fb"
RECEPTOR_SHA256 = "73e6363a5f48d125a5ecadb793c7dd4a34ea69a7e063ae8066cbabbe57e36b77"


def check_receptors(directory):
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*/*_rec.pdb")):
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != RECEPTOR_SHA256:
        raise ValueError(f"Unexpected CrossDocked receptors in {directory}. Move it aside and retry.")


def prepare_receptors(data):
    import tempfile
    from urllib.request import urlretrieve
    from zipfile import ZipFile

    folder = data / "crossdocked"
    target = folder / "test_set"
    if target.is_dir() and any(target.iterdir()):
        check_receptors(target)
        return
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        archive = folder / "test_set.zip"
        if not archive.exists():
            archive = Path(tmp) / "test_set.zip"
            urlretrieve(RECEPTOR_URL, archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != RECEPTOR_ZIP_SHA256:
            raise ValueError(f"Unexpected CrossDocked receptor archive at {archive}")
        with ZipFile(archive) as source:
            source.extractall(tmp)
        unpacked = Path(tmp) / "test_set"
        check_receptors(unpacked)
        unpacked.rename(target)
