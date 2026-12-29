"""Fetch the CrossDocked pocket archive and the experiment split from Google Drive."""
import tarfile
import tempfile
from pathlib import Path

from dataset.build.crossdocked import check_pockets, read_split

DATA = Path(__file__).resolve().parents[1] / "data"


def download(file_id, path):
    import gdown

    path.parent.mkdir(parents=True, exist_ok=True)
    if not gdown.download(id=file_id, output=str(path), resume=True):
        raise RuntimeError(f"Download failed for {path.name}")


def prepare(data=DATA):
    split = data / "split_by_name.pt"
    if not split.is_file():
        download("1mycOKpphVBQjxEbpn1AwdpQs8tNVbxKY", split)
    inventory = read_split(split)
    pockets = data / "crossdocked_pocket10"
    if pockets.is_dir() and any(pockets.iterdir()):
        check_pockets(pockets, inventory)
        return
    archive = data / "crossdocked_pocket10.tar.gz"
    fetched = not archive.exists()
    if fetched:
        download("10KGuj15mxOJ2FBsduun2Lggzx0yPreEU", archive)
    with tempfile.TemporaryDirectory(dir=data) as temp:
        with tarfile.open(archive) as tar:
            tar.extractall(temp, filter="data")
        check_pockets(Path(temp) / pockets.name, inventory)
        (Path(temp) / pockets.name).rename(pockets)
    if fetched:
        archive.unlink()


if __name__ == "__main__":
    prepare()
