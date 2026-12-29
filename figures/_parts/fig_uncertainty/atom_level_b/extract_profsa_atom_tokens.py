"""Extract PER-ATOM pocket token embeddings from the frozen ProFSA pretrained encoder.

CPU only. Reproduces the original lp_edrscc_v2 test pipeline:
  make_lmdb.build_entry (unmodified, imported)  ->  test LMDB (scratch)
  ProFSADataset (unmodified, imported; seed=0, max_pocket_atoms=256, shuffle=False)
  DrugCLIPReg built from probe_run_resolved_config.yaml + checkpoint/last.ckpt (frozen encoder)
and captures the pocket encoder's final per-token output ([B,L,512], drugclip.py:81).

Token -> atom mapping: the crop index is replayed independently (same numpy_seed(0,1) and the
same float32 weight computation as CroppingPocketDockingPoseDataset) and then VERIFIED against
(a) the crop produced by the unmodified unicore/ProFSA dataset sub-chain and (b) the normalized
pocket_src_coord that actually entered the model. Coordinates in the mapping are the original
PDB-text coordinates (parsed as float64, exactly as in the PDB file).

Run with cwd = exps/task1/_shared/260923_atom_level_b, in a venv with UniCore and ProFSA's dependencies ($PROFSA_VENV):
  CUDA_VISIBLE_DEVICES="" $PROFSA_VENV/bin/python <this file>
"""
import os
import sys
import time
import pickle
import shutil
import argparse
import importlib.util

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
PZ = f"{REPO}/model_zoo/baselines/ProFSA"
P = f"{REPO}/task1-affinity_regression/baselines/profsa"
sys.path.insert(0, P)

from src.dataset.profsa import ProFSADataset                           # noqa: E402
from src.model.drugclip import DrugCLIPReg                             # noqa: E402
from src.dataset.components.unimol import (                            # noqa: E402
    AffinityDataset, RemoveHydrogenPocketDataset, CroppingPocketDockingPoseDataset)
from src.dataset.components.unimol import data_utils as uni_du         # noqa: E402
from unicore.data import LMDBDataset                                   # noqa: E402

spec = importlib.util.spec_from_file_location("make_lmdb", f"{P}/_edrscc/src/make_lmdb.py")
make_lmdb = importlib.util.module_from_spec(spec); spec.loader.exec_module(make_lmdb)
# one level deeper, so re-point its path constants (code itself unchanged).
make_lmdb.LP = f"{REPO}/dataset/data/pdbbind/raw/LP_PDBBind.csv"
make_lmdb.STRUCT_BASES = [f"{REPO}/dataset/data/pdbbind/structures/pbpp-2020"]

STRUCT = f"{REPO}/dataset/data/pdbbind/structures/pbpp-2020"
PIDS_CSV = f"{REPO}/figures/fig-uncertainty/representation/oof-predictions.csv"
CFG = f"{PZ}/cfg/probe_run_resolved_config.yaml"
CKPT = f"{PZ}/checkpoint/last.ckpt"
CACHE = f"{PZ}/representation/repr_lp_edrscc_v2_test_seed0.pt"
DICT_DIR = f"{P}/src/dataset/components/unimol/dictionary"
MAX_ATOMS, SEED = 256, 0


def parse_pocket_meta(pdb):
    """Mirror of make_lmdb.parse_pocket that also keeps per-atom identity (same filters, same order)."""
    elems, coords, meta = [], [], []
    with open(pdb) as f:
        for line in f:
            if line[:4] != "ATOM" and line[:6] != "HETATM":
                continue
            name = line[12:16].strip()
            if name.startswith("H") or (len(name) > 1 and name[0].isdigit() and name[1] == "H"):
                continue
            elem = line[76:78].strip() or name[0]
            elem = elem[0].upper() + elem[1:].lower() if len(elem) > 1 else elem.upper()
            if elem == "H" or elem not in make_lmdb.POCKET_ELEMS:
                continue
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            elems.append(elem); coords.append([x, y, z])
            meta.append((line[21].strip(), int(line[22:26]), line[26].strip(), line[17:20].strip(),
                         name, line[16].strip(), line[:6].strip(), x, y, z))
    return elems, np.array(coords, dtype=np.float64), meta


def replay_crop(coords32):
    """Exactly CroppingPocketDockingPoseDataset's index draw (cropping_dataset.py:177-226)."""
    n = len(coords32)
    if n <= MAX_ATOMS:
        return np.arange(n)
    with uni_du.numpy_seed(SEED, 1):
        distance = np.linalg.norm(coords32 - coords32.mean(axis=0), axis=1)
        distance += 1
        x = np.reciprocal(distance); x -= np.max(x); w = np.exp(x) / np.sum(np.exp(x))
        return np.random.choice(n, MAX_ATOMS, replace=False, p=w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="profsa")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    assert not torch.cuda.is_available()

    pids = [str(p).lower() for p in pd.read_csv(PIDS_CSV)["pid"]]
    assert len(pids) == len(set(pids)) == 732
    lp = pd.read_csv(make_lmdb.LP).rename(columns={"Unnamed: 0": "pid", "value": "pK"})
    pk = dict(zip(lp["pid"].astype(str).str.lower(), lp["pK"]))

    # ---- 1. LMDB with the unmodified make_lmdb.build_entry -------------------------------
    work = os.path.join(a.out_dir, "_lmdb"); os.makedirs(work, exist_ok=True)
    for d in ("dict_mol.txt", "dict_pkt.txt"):
        shutil.copy(os.path.join(DICT_DIR, d), os.path.join(work, d))
    entries, metas = [], {}
    for pid in pids:
        e, st = make_lmdb.build_entry(pid, pk[pid])
        assert e is not None, (pid, st)
        assert make_lmdb.resolve(pid)[0].startswith(STRUCT), pid
        el, xyz, meta = parse_pocket_meta(f"{STRUCT}/{pid}/{pid}_pocket.pdb")
        assert el == e["pocket_atoms"] and np.array_equal(xyz, e["pocket_coordinates"]), pid
        entries.append(e); metas[pid] = (el, xyz, meta)
    make_lmdb.write_lmdb(entries, os.path.join(work, "test.lmdb"))
    print(f"[lmdb] {len(entries)} entries  {time.time()-t0:.1f}s", flush=True)

    # ---- 2. crop replay, verified vs the unmodified dataset sub-chain --------------------
    # (separate copy: lmdb refuses to open the same file twice in one process)
    shutil.copy(os.path.join(work, "test.lmdb"), os.path.join(work, "test_cropcheck.lmdb"))
    raw = LMDBDataset(os.path.join(work, "test_cropcheck.lmdb"))
    sub = AffinityDataset(raw, SEED, "atoms", "coordinates", "pocket_atoms", "pocket_coordinates", "label")
    sub = RemoveHydrogenPocketDataset(sub, "pocket_atoms", "pocket_coordinates", "holo_pocket_coordinates", True, True)
    sub = CroppingPocketDockingPoseDataset(sub, SEED, "pocket_atoms", "pocket_coordinates",
                                           "holo_pocket_coordinates", MAX_ATOMS)
    crop_idx = {}
    for i in range(len(sub)):
        dd = sub[i]; pid = str(dd["pocket"]).lower()
        el, xyz, _ = metas[pid]
        idx = replay_crop(xyz.astype(np.float32))
        assert np.array_equal(dd["pocket_coordinates"], xyz.astype(np.float32)[idx]), pid
        assert list(dd["pocket_atoms"]) == [el[j] for j in idx], pid
        crop_idx[pid] = idx
    print(f"[crop] replay == dataset crop for all {len(crop_idx)}", flush=True)

    # ---- 3. model ------------------------------------------------------------------------
    cfg = OmegaConf.load(CFG).model.cfg
    cfg.data_dir = work
    cfg.pretrained_weights = None           # load ourselves to audit missing/unexpected keys
    model = DrugCLIPReg(cfg)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
    sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
    # the original DrugCLIPReg.load_pretrained runs BEFORE classification_head exists, so any head
    # keys in the release ckpt are ignored there; mirror that (head is irrelevant: only its input is used)
    sd = {k: v for k, v in sd.items() if not k.startswith("classification_head")}
    res = model.load_state_dict(sd, strict=False)
    enc_missing = [k for k in res.missing_keys if not k.startswith("classification_head")]
    assert not enc_missing, enc_missing
    print(f"[ckpt] missing(non-head)=0 missing(head)={len(res.missing_keys)} unexpected={res.unexpected_keys}")
    model.eval()

    cap = {}
    model.pocket_model.encoder.register_forward_hook(lambda m, i, o: cap.__setitem__("tok", o[0].detach().float()))
    model.classification_head.register_forward_pre_hook(lambda m, i: cap.__setitem__("cat", i[0].detach().float()))

    ds = ProFSADataset(data_dir=work, data_file="test.lmdb", mol_dict_file="dict_mol.txt",
                       pocket_dict_file="dict_pkt.txt", max_pocket_atoms=MAX_ATOMS, max_seq_len=512,
                       shuffle=False, seed=SEED, ligand_atoms_key="atoms", ligand_coord_key="coordinates",
                       pocket_atoms_key="pocket_atoms", pocket_coord_key="pocket_coordinates",
                       affinity_key="label")
    loader = DataLoader(ds, collate_fn=ds.dataset.collater, batch_size=a.batch_size, num_workers=0, shuffle=False)
    pad, bos, eos = ds.pocket_dict.pad(), ds.pocket_dict.bos(), ds.pocket_dict.eos()

    cache = torch.load(CACHE, weights_only=False)["features"]
    out, rows = {}, []
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            ni = batch["net_input"]
            model(**ni)
            tok, cat = cap["tok"], cap["cat"]
            for i, pid in enumerate(str(n).lower() for n in batch["pocket_name"]):
                t = ni["pocket_src_tokens"][i]
                n = int((t != pad).sum()) - 2
                assert t[0] == bos and t[n + 1] == eos and (t[n + 2:] == pad).all()
                idx = crop_idx[pid]; assert n == len(idx), pid
                el, xyz, meta = metas[pid]
                # verify tokens + model-input coords against the mapping
                assert [ds.pocket_dict[int(v)] for v in t[1:n + 1]] == [el[j] for j in idx], pid
                c32 = xyz.astype(np.float32)[idx]
                cin = ni["pocket_src_coord"][i, 1:n + 1].numpy()
                assert np.array_equal(cin, (c32 - c32.mean(axis=0)).astype(np.float32)), pid
                emb = tok[i, 1:n + 1].numpy()
                cls = tok[i, 0].numpy()
                assert np.allclose(cls, cat[i, 512:].numpy(), atol=1e-6)
                assert np.isfinite(emb).all() and np.isfinite(cls).all(), pid
                mp = [meta[j] for j in idx]
                out[pid] = {
                    "tokens": emb.astype(np.float16),
                    "cls": cls.astype(np.float32),
                    "src_atom_index": idx.astype(np.int32),  # row in heavy-CNOS parse order of {pid}_pocket.pdb
                    "chain": np.array([m[0] for m in mp]), "resnum": np.array([m[1] for m in mp], dtype=np.int32),
                    "icode": np.array([m[2] for m in mp]), "resname": np.array([m[3] for m in mp]),
                    "atom_name": np.array([m[4] for m in mp]), "altloc": np.array([m[5] for m in mp]),
                    "record": np.array([m[6] for m in mp]), "element": np.array([el[j] for j in idx]),
                    "xyz": np.array([[m[7], m[8], m[9]] for m in mp], dtype=np.float64),
                    "n_pocket_heavy_atoms_CNOS": len(el), "n_tokens": n,
                }
                assert np.array_equal(out[pid]["xyz"], xyz[idx])
                ref = cache[pid]
                rp, rl = ref[512:], ref[:512]
                lig = cat[i, :512].numpy()
                cos = lambda u, v: float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
                rows.append(dict(pid=pid, n_pocket_heavy_atoms_CNOS=len(el), n_tokens=n, cropped=len(el) > MAX_ATOMS,
                                 cos_pocket_cls=cos(cls, rp), maxabs_pocket_cls=float(np.abs(cls - rp).max()),
                                 cos_ligand_cls=cos(lig, rl), maxabs_ligand_cls=float(np.abs(lig - rl).max())))
            if bi % 10 == 0:
                print(f"[fwd] {len(out)}/{len(ds)}  {time.time()-t0:.1f}s", flush=True)

    assert set(out) == set(pids)
    with open(os.path.join(a.out_dir, "profsa_atom_tokens.pkl"), "wb") as f:
        pickle.dump({"pids": pids, "data": out,
                     "meta": dict(model="ProFSA pretrained (checkpoint/last.ckpt), pocket encoder final layer "
                                  "(post final LN), tokens 1..n (no CLS/SEP/PAD), fp16",
                                  crop="CroppingPocketDockingPoseDataset seed=0, max 256; token order = crop order",
                                  xyz="original PDB frame (exact PDB text values)")}, f, protocol=4)
    df = pd.DataFrame(rows).set_index("pid").loc[pids].reset_index()
    df.to_csv(os.path.join(a.out_dir, "profsa_cls_check.csv"), index=False)
    print(f"[lmdb kept] {work}")
    print(df[["cos_pocket_cls", "maxabs_pocket_cls", "cos_ligand_cls"]].describe().to_string())
    print(f"cropped: {int(df.cropped.sum())}/{len(df)}   total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
