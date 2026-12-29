#!/usr/bin/env python
"""
Extract ESM-2 (facebook/esm2_t33_650M_UR50D, final layer, 1280-D) per-residue
embeddings for the pocket residues of PDBbind complexes, as a sequence-only
control representation.

CPU-only. Needs torch, transformers and gemmi (the ProFSA venv, $PROFSA_VENV, was used). Run with
cwd = exps/task1/_shared/260923_atom_level_b:
  CUDA_VISIBLE_DEVICES="" $PROFSA_VENV/bin/python <this file>

See README.md in this folder for the full method description and caveats.
"""
import os

# Must be set before importing torch / transformers.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("MKL_NUM_THREADS", "12")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import csv
import json
import time
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmModel

N_THREADS = 12
torch.set_num_threads(N_THREADS)

MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
LAYER_DIM = 1280
WINDOW = 1022
STRIDE = 512

REPO_ROOT = Path(__file__).resolve().parents[4]
CSV_PATH = REPO_ROOT / "figures/fig-uncertainty/representation/oof-predictions.csv"
STRUCT_DIR = REPO_ROOT / "dataset/data/pdbbind/structures/pbpp-2020"
OUT_DIR = Path("esm2")  # under the working directory
OUT_PKL = OUT_DIR / "esm2_residue_tokens.pkl"
LOG_PATH = OUT_DIR / "run_log.json"

STANDARD_AA_MAP = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def one_letter(resname: str) -> str:
    """Map a residue name to a single ESM-alphabet letter.

    Standard 20 amino acids -> their canonical letter.
    MSE (selenomethionine) -> 'M' (explicit special case, per spec).
    Everything else (waters, ions, other modified/nonstandard residues,
    e.g. PCA, SEC) -> 'X'.
    """
    if resname == "MSE":
        return "M"
    return STANDARD_AA_MAP.get(resname, "X")


def load_pids(csv_path: Path):
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        pids = [row["pid"] for row in reader]
    # de-duplicate while preserving order (CSV is expected to be 1 row/pid)
    seen = set()
    out = []
    for p in pids:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def build_pocket_keep_set(pocket_path: Path):
    """Return {(chain, resnum, icode): resname} for standard-AA ATOM residues
    in the pocket file, plus a count of duplicate-key collisions seen."""
    st = gemmi.read_structure(str(pocket_path))
    keep = {}
    dup = 0
    for chain in st[0]:
        for res in chain:
            if res.het_flag == "A" and res.name in STANDARD_AA_MAP:
                key = (chain.name, res.seqid.num, res.seqid.icode.strip())
                if key in keep and keep[key] != res.name:
                    dup += 1
                keep[key] = res.name
    return keep, dup


def embed_sequence(seq: str, tokenizer, model) -> np.ndarray:
    """Run ESM-2 on a single chain sequence, return [len(seq), LAYER_DIM]
    float32 embeddings from the final hidden layer, BOS/EOS dropped.
    Sequences longer than WINDOW residues are processed as overlapping
    windows (stride STRIDE) and overlaps are averaged."""
    n = len(seq)
    if n == 0:
        return np.zeros((0, LAYER_DIM), dtype=np.float32)

    if n <= WINDOW:
        enc = tokenizer(seq, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc)
        h = out.last_hidden_state[0].to(torch.float32).numpy()
        return h[1 : 1 + n]

    acc = np.zeros((n, LAYER_DIM), dtype=np.float32)
    cnt = np.zeros((n, 1), dtype=np.float32)
    start = 0
    while True:
        end = min(start + WINDOW, n)
        sub = seq[start:end]
        enc = tokenizer(sub, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc)
        h = out.last_hidden_state[0].to(torch.float32).numpy()
        L = end - start
        acc[start:end] += h[1 : 1 + L]
        cnt[start:end] += 1.0
        if end == n:
            break
        start += STRIDE
    acc /= cnt
    return acc


def process_pid(pid: str, tokenizer, model, stats: dict):
    protein_path = STRUCT_DIR / pid / f"{pid}_protein.pdb"
    pocket_path = STRUCT_DIR / pid / f"{pid}_pocket.pdb"
    if not protein_path.exists() or not pocket_path.exists():
        return None, f"missing structure file(s): {protein_path.exists()=} {pocket_path.exists()=}"

    pocket_keep, dup = build_pocket_keep_set(pocket_path)
    stats["dup_pocket_keys"] += dup
    if not pocket_keep:
        return None, "no standard-AA ATOM residues found in pocket file"
    stats["total_pocket_std_residues"] += len(pocket_keep)

    st_prot = gemmi.read_structure(str(protein_path))

    out_tokens, out_chain, out_resnum, out_icode, out_resname = [], [], [], [], []
    found_keys = set()

    for chain in st_prot[0]:
        chain_keys = []
        letters = []
        for res in chain:
            key = (chain.name, res.seqid.num, res.seqid.icode.strip())
            chain_keys.append(key)
            letters.append(one_letter(res.name))

        if not any(k in pocket_keep for k in chain_keys):
            continue  # this chain has no pocket residues, skip embedding it

        seq = "".join(letters)
        emb = embed_sequence(seq, tokenizer, model)
        stats["n_esm_forward_chains"] += 1
        stats["n_esm_forward_residues"] += len(seq)

        for idx, key in enumerate(chain_keys):
            if key in pocket_keep and key not in found_keys:
                found_keys.add(key)
                out_tokens.append(emb[idx])
                out_chain.append(key[0])
                out_resnum.append(key[1])
                out_icode.append(key[2])
                out_resname.append(pocket_keep[key])

    missing = set(pocket_keep) - found_keys
    if missing:
        stats["missing_records"].append(
            {"pid": pid, "n_missing": len(missing), "n_expected": len(pocket_keep),
             "missing_keys": sorted(list(missing))[:20]}  # cap list for log size
        )
        stats["total_missing"] += len(missing)

    if not out_tokens:
        return None, "no pocket residues could be matched to any protein chain"

    tokens = np.stack(out_tokens).astype(np.float16)
    result = {
        "tokens": tokens,
        "chain": np.array(out_chain),
        "resnum": np.array(out_resnum, dtype=np.int64),
        "icode": np.array(out_icode),
        "resname": np.array(out_resname),
    }
    stats["total_tokens_written"] += tokens.shape[0]
    return result, None


def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pids = load_pids(CSV_PATH)
    print(f"[esm2] {len(pids)} pids loaded from {CSV_PATH}", flush=True)

    print(f"[esm2] loading tokenizer/model {MODEL_NAME} (CPU, {N_THREADS} threads)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = EsmModel.from_pretrained(MODEL_NAME)
    model.eval()
    model.to("cpu")
    load_time = time.time() - t_start
    print(f"[esm2] model loaded in {load_time:.1f}s", flush=True)

    stats = {
        "total_pocket_std_residues": 0,
        "total_tokens_written": 0,
        "total_missing": 0,
        "dup_pocket_keys": 0,
        "n_esm_forward_chains": 0,
        "n_esm_forward_residues": 0,
        "missing_records": [],
    }
    failed = []
    data = {}

    for i, pid in enumerate(pids):
        try:
            result, reason = process_pid(pid, tokenizer, model, stats)
        except Exception as e:  # noqa: BLE001 - keep the batch running
            failed.append({"pid": pid, "error": repr(e)})
            print(f"[esm2] {i+1}/{len(pids)} {pid} EXCEPTION: {e!r}", flush=True)
            continue

        if result is None:
            failed.append({"pid": pid, "error": reason})
            print(f"[esm2] {i+1}/{len(pids)} {pid} SKIPPED: {reason}", flush=True)
            continue

        data[pid] = result

        if (i + 1) % 25 == 0 or (i + 1) == len(pids):
            elapsed = time.time() - t_start
            print(f"[esm2] {i+1}/{len(pids)} done, elapsed={elapsed:.1f}s", flush=True)

    # NaN check
    nan_pids = []
    for pid, d in data.items():
        if not np.isfinite(d["tokens"].astype(np.float32)).all():
            nan_pids.append(pid)

    total_time = time.time() - t_start

    meta = {
        "model": MODEL_NAME,
        "layer": "final hidden layer (layer 33, i.e. last_hidden_state)",
        "embedding_dim": LAYER_DIM,
        "dtype": "float16",
        "device": "cpu",
        "n_threads": N_THREADS,
        "window": WINDOW,
        "stride": STRIDE,
        "csv_source": str(CSV_PATH),
        "structures_dir": str(STRUCT_DIR),
        "n_pids_in_csv": len(pids),
        "n_pids_with_output": len(data),
        "n_pids_failed": len(failed),
        "failed_pids": failed,
        "total_pocket_std_residues_expected": stats["total_pocket_std_residues"],
        "total_tokens_written": stats["total_tokens_written"],
        "total_missing_pocket_residues": stats["total_missing"],
        "missing_records": stats["missing_records"],
        "dup_pocket_keys_seen": stats["dup_pocket_keys"],
        "n_esm_forward_chains": stats["n_esm_forward_chains"],
        "n_esm_forward_residues": stats["n_esm_forward_residues"],
        "nan_or_inf_pids": nan_pids,
        "model_load_time_sec": load_time,
        "total_runtime_sec": total_time,
        "notes": (
            "Per-chain sequences are built from OBSERVED residues in file order "
            "(ATOM+HETATM as they appear in *_protein.pdb), one letter per residue "
            "keyed by (chain, seqid.num, seqid.icode). Unresolved/missing residues "
            "in the numbering are simply absent from the file, so real chain gaps "
            "are collapsed (the two flanking observed residues become adjacent in "
            "the sequence fed to ESM-2); this is accepted per spec. Residue-name "
            "mapping: standard 20 AA -> canonical letter; MSE -> 'M' (explicit "
            "special case); anything else (waters, ions, other modified/nonstandard "
            "residues such as PCA/SEC) -> 'X'. A protein chain is embedded with "
            "ESM-2 only if it contains >=1 residue matching the pocket file's "
            "standard-AA ATOM-record keep-set; only those matching residues' "
            "embeddings are kept in the output. Chains longer than "
            f"{WINDOW} residues are processed as overlapping windows of "
            f"{WINDOW} with stride {STRIDE}, averaging embeddings in overlapping "
            "regions."
        ),
    }

    print(f"[esm2] saving pickle to {OUT_PKL}", flush=True)
    pd.to_pickle({"data": data, "meta": meta}, OUT_PKL)

    with open(LOG_PATH, "w") as f:
        json.dump(meta, f, indent=2, default=str)

    print("[esm2] DONE", flush=True)
    print(f"[esm2] pids: {len(pids)} total, {len(data)} with output, {len(failed)} failed", flush=True)
    print(f"[esm2] pocket std residues expected={stats['total_pocket_std_residues']} "
          f"written={stats['total_tokens_written']} missing={stats['total_missing']}", flush=True)
    print(f"[esm2] nan/inf pids: {len(nan_pids)}", flush=True)
    print(f"[esm2] total runtime: {total_time:.1f}s ({total_time/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
