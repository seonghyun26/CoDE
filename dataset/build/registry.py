"""Ordered commands for the published datasets. Paths are relative to dataset/."""
from dataclasses import dataclass
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1]
DATASETS = {"pretrain": "plinder", "task1": "pdbbind", "task2": "crossdocked"}


@dataclass(frozen=True)
class Step:
    script: str
    args: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()

    def complete(self, root: Path) -> bool:
        return bool(self.outputs) and all((root / p).is_file() and (root / p).stat().st_size
                                          for p in self.outputs)


CORPUS = "dataset/data/pretrain/xray_resample_plinder_v2_perelem"
CLEAN = "dataset/data/pretrain/xray_resample_CoDE_pretrain_v1"
MANIFEST = ("train_manifest.npz", "train_available.npy", "resample.json")
BOX = ("box116.dat", "box116_meta.json")

PIPELINES = {
    "pretrain": {
        "download": (
            Step("01_select.py", ("--version", "v2"), ("voxbind/splits/plinder/v2/plinder_selected.csv",)),
            Step("03_download.py", ("--what", "both")),
        ),
        "process": (
            Step("04_build_corpus.py", ("--version", "v2"), (
                "dataset/data/pretrain/data_train_plinder_v2_perelem.pt",
                *(f"{CORPUS}/{name}" for name in MANIFEST),
            )),
            Step("05_make_boxes.py", outputs=tuple(f"{CORPUS}/{name}" for name in BOX)),
            Step("02_make_clean_corpus.py", ("--frozen",), tuple(
                f"{CLEAN}/{name}" for name in (*MANIFEST, *BOX, "loader_contract.json")
            )),
        ),
    },
    "task1": {
        "download": tuple(Step("01a_pdbbind_acquire.py", (cmd,))
                          for cmd in ("structures", "index", "general", "density")),
        "process": (
            Step("01b_pdbbind_preprocess.py", ("voxelize", "--element_filter", "all")),
            Step("01b_pdbbind_preprocess.py", (
                "voxelize", "--ligand_vdw", "--element_filter", "all", "--no_density",
                "--out_dir", "dataset/data/pdbbind/voxels_ligvdw",
            )),
            Step("01b_pdbbind_preprocess.py", (
                "poolnorm", "--element_filter", "all", "--stats_source", "reference",
            )),
        ),
    },
    "task2": {
        "download": (
            Step("download.py"),
            Step("preprocess_crossdocked.py"),
            Step("00a_density_download.py"),
        ),
        "process": (Step("00b_density_preprocess.py"),),
    },
}
