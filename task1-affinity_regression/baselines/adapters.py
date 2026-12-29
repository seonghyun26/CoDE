"""Model wrappers for native training scripts and prediction formats."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.paths import NATIVE, CASF_RESULTS as CASF

from baselines.benchmark import V2


def per_seed_csv(pred: str = "pred", pid: str = "pid"):
    def read(path: Path) -> dict:
        with open(path) as fh:
            return {r[pid].lower(): float(r[pred]) for r in csv.DictReader(fh) if r[pred] not in ("", "nan")}

    return read


def per_seed_jsonl(pred: str, pid: str = "id"):
    def read(path: Path) -> dict:
        out = {}
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    out[str(d[pid]).lower()] = float(d[pred])
        return out

    return read


def hbgsa_json(path: Path) -> dict:
    d = json.loads(path.read_text())
    return {str(p).lower(): float(v) for p, v in zip(d["pdb_id"], d["pred"])}


class Wide:
    """One file holding every seed as a column (pred_seed0, pred_seed1, ...)."""

    def __init__(self, path: Path, column: str = "pred_seed{seed}"):
        self.path, self.column = path, column

    def seeds(self) -> list:
        if not self.path.exists():
            return []
        with open(self.path) as fh:
            header = next(csv.reader(fh))
        pat = re.compile("^" + re.escape(self.column).replace(r"\{seed\}", r"(\d+)") + "$")
        return sorted(int(m.group(1)) for h in header if (m := pat.match(h)))

    def read(self, seed: int) -> dict:
        col = self.column.format(seed=seed)
        with open(self.path) as fh:
            return {r["pid"].lower(): float(r[col]) for r in csv.DictReader(fh) if r[col] not in ("", "nan")}


@dataclass(frozen=True)
class Baseline:
    label: str
    family: str
    mode: str
    test: Path
    casf: Path | None = None
    variant: str | None = None
    test_reader: Callable | None = per_seed_csv()
    casf_reader: Callable = per_seed_csv()
    sign_free: bool = False

    def seeds(self, requested):
        return (0,) if self.mode == "zero_shot" else requested

    def sources(self, split, kind):
        """Locate the training output for this split."""
        if kind == "casf":
            if split == V2 and self.casf:
                yield self.casf, self.casf_reader
            return
        short = "v2" if split == V2 else split.removeprefix(V2 + "_")
        path = str(self.test).format(
            hbgsa="v2" if split == V2 else "v2_" + short,
            split=split,
            short=short,
            seed="{seed}",
            dta="v2" if split == V2 else split,
            aev="edrscc" if split == V2 else split,
        )
        source = Path(path)
        yield (Wide(source) if self.test_reader is None else source), self.test_reader


BASELINES: dict[str, Baseline] = {
    "aevplig": Baseline(
        "AEV-PLIG (Commun. Chem. 2025): GATv2 over radial-AEV ligand graphs",
        "aevplig",
        "trained",
        NATIVE / "aevplig/results/aevplig_{aev}_preds.csv",
        CASF / "AEV_casf2016_preds_seed{seed}.csv",
        test_reader=None,
    ),
    "bindnet": Baseline(
        "BindNet (ICLR 2024): trained from scratch, the released weights are restricted",
        "bindnet",
        "trained",
        NATIVE / "bindnet/preds/{split}/BindNet_seed{seed}.csv",
        CASF / "BindNet_casf2016_preds_seed{seed}.csv",
        variant="scratch",
    ),
    "bindnet_ft": Baseline(
        "BindNet fine-tuned from the BioLiP checkpoint",
        "bindnet",
        "trained",
        NATIVE / "bindnet/preds/ft/{split}/BindNet_seed{seed}.csv",
        None,
        variant="ft",
    ),
    "cheapnet": Baseline(
        "CheapNet (ICLR 2025): hierarchical cross-attention over atom clusters",
        "cheapnet",
        "trained",
        NATIVE / "cheapnet/_edrscc/preds_{split}_seed{seed}.jsonl",
        NATIVE / "cheapnet/_edrscc/preds_casf_seed{seed}.jsonl",
        test_reader=per_seed_jsonl("pred"),
        casf_reader=per_seed_jsonl("pred"),
    ),
    "dsmbind": Baseline(
        "DSMBind (bioRxiv 2023): unsupervised binding energy, zero-shot, |r| and |rho|",
        "dsmbind",
        "zero_shot",
        NATIVE / "dsmbind/results/dsmbind_edrscc_preds.csv",
        NATIVE / "dsmbind/results/dsmbind_casf2016_zeroshot_preds.csv",
        test_reader=per_seed_csv("score"),
        casf_reader=per_seed_csv("score"),
        sign_free=True,
    ),
    "deepdta": Baseline(
        "DeepDTA (Bioinformatics 2018) via DeepPurpose: sequence + SMILES",
        "dta",
        "trained",
        NATIVE / "dta/result/preds_DeepDTA_{dta}_seed{seed}.csv",
        CASF / "DeepDTA_casf2016_preds_seed{seed}.csv",
        variant="deepdta",
    ),
    "moltrans": Baseline(
        "MolTrans (Bioinformatics 2021) via DeepPurpose: sequence + SMILES",
        "dta",
        "trained",
        NATIVE / "dta/result/preds_MolTrans_{dta}_seed{seed}.csv",
        CASF / "MolTrans_casf2016_preds_seed{seed}.csv",
        variant="moltrans",
    ),
    "get": Baseline(
        "GET (ICML 2024): E(3)-equivariant generalist interaction transformer",
        "get",
        "trained",
        NATIVE / "get/_edrscc/preds_GET_{short}_seed{seed}.jsonl",
        NATIVE / "get/_casf_get/preds/preds_GET_casf5_seed{seed}.jsonl",
        test_reader=per_seed_jsonl("label"),
        casf_reader=per_seed_jsonl("pred"),
        variant="GET",
    ),
    "egnn": Baseline(
        "EGNN, as shipped in the GET repo",
        "get",
        "trained",
        NATIVE / "get/_edrscc/preds_EGNN_{short}_seed{seed}.jsonl",
        NATIVE / "get/_casf_get/preds/preds_EGNN_casf5_seed{seed}.jsonl",
        test_reader=per_seed_jsonl("label"),
        casf_reader=per_seed_jsonl("pred"),
        variant="EGNN",
    ),
    "egnn_td": Baseline(
        "the GET repo's EGNN with N(0, 1 A) coordinate noise in training and inference (noisy_sigma 1); "
        "reported as EGNN + TargetDiff until 2026-10-10, which it is not (td_egnn_enc is)",
        "get",
        "trained",
        NATIVE / "get/_edrscc/preds_EGNN_TD_{short}_seed{seed}.jsonl",
        NATIVE / "get/_casf_get/preds/preds_EGNN_TD_casf5_seed{seed}.jsonl",
        test_reader=per_seed_jsonl("label"),
        casf_reader=per_seed_jsonl("pred"),
        variant="EGNN_TD",
    ),
    "td_egnn": Baseline(
        "EGNN, TargetDiff's property-prediction code",
        "targetdiff",
        "trained",
        NATIVE / "targetdiff/preds/{split}/egnn_seed{seed}.csv",
        NATIVE / "targetdiff/preds/casf2016/egnn_seed{seed}.csv",
        variant="egnn",
    ),
    "td_egnn_enc": Baseline(
        "EGNN + TargetDiff: the same EGNN on the hidden states of TargetDiff's pretrained diffusion model",
        "targetdiff",
        "trained",
        NATIVE / "targetdiff/preds/{split}/egnn_enc_seed{seed}.csv",
        NATIVE / "targetdiff/preds/casf2016/egnn_enc_seed{seed}.csv",
        variant="egnn_enc",
    ),
    "geossl": Baseline(
        "GeoSSL-DDM (arXiv 2206.13602): small-molecule SchNet, frozen, + MLP probe",
        "geossl",
        "frozen_probe",
        NATIVE / "geossl/results/preds_GEOSSL_{short}_seed{seed}.jsonl",
        NATIVE / "geossl/results/preds_GEOSSL_casf_core_seed{seed}.jsonl",
        test_reader=per_seed_jsonl("label"),
        casf_reader=per_seed_jsonl("label"),
    ),
    "hbgsa": Baseline(
        "HBGSA (arXiv 2604.23115): H-bond graph model, our 3.06M reimplementation",
        "hbgsa",
        "trained",
        NATIVE / "hbgsa/results/preds_edrscc_{hbgsa}_3p06m_seed{seed}.json",
        NATIVE / "hbgsa/results/preds_casf2016_hbgsa_3p06m_seed{seed}.json",
        test_reader=hbgsa_json,
        casf_reader=hbgsa_json,
    ),
    "honestaffinity": Baseline(
        "HonestAffinity (arXiv 2606.03422): frozen ESM-2 features + trained head",
        "honestaffinity",
        "trained",
        NATIVE / "honestaffinity/preds/{split}/HonestAffinity_v2_seed{seed}.csv",
        CASF / "HonestAffinity_casf2016_preds_seed{seed}.csv",
    ),
    "ipnet_frozen": Baseline(
        "IPNet from IPDiff (ICLR 2024): released network, frozen, + MLP head",
        "ipnet",
        "frozen_probe",
        NATIVE / "ipdiff/preds/frozen/{split}/IPNet_frozen_seed{seed}.csv",
        CASF / "IPNet_frozen_casf2016_preds_seed{seed}.csv",
        variant="frozen",
    ),
    "ipnet_scratch": Baseline(
        "IPNet from IPDiff (ICLR 2024): the same network trained from scratch",
        "ipnet",
        "trained",
        NATIVE / "ipdiff/preds/scratch/{split}/IPNet_scratch_seed{seed}.csv",
        CASF / "IPNet_scratch_casf2016_preds_seed{seed}.csv",
        variant="scratch",
    ),
    "nesso": Baseline(
        "Nesso-1 (Recursion, 2026): zero-shot co-folding affinity; trained on our test sets",
        "nesso",
        "zero_shot",
        NATIVE / "nesso/_edrscc/predictions_v2.csv",
        CASF / "Nesso_casf2016_preds_seed{seed}.csv",
        test_reader=per_seed_csv("pred_pIC50"),
    ),
    "profsa": Baseline(
        "ProFSA (ICLR 2024): pretrained pocket encoder, frozen, + regression head",
        "profsa",
        "frozen_probe",
        NATIVE / "profsa/preds/{split}/ProFSA_v2_seed{seed}.csv",
        NATIVE / "profsa/_casf/profsa_casf5_seed{seed}.csv",
    ),
}

GROUPS = {"all": list(BASELINES)} | {
    mode: [k for k, b in BASELINES.items() if b.mode == mode]
    for mode in ("trained", "frozen_probe", "zero_shot")
}
