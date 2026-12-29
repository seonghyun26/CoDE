"""make_data.py — build CheapNet cross_dataset graphs for a frozen voxbind split.

Mirrors CheapNet/GIGN's preprocessing (cross_dataset/preprocessing.py +
dataset_CheapNet.py::mols2graphs) but reads structures from OUR repo tree and
buckets complexes by a frozen ``voxbind.splits`` manifest. Per complex:

  1. stage {pid}_protein.pdb + {pid}_ligand.mol2 (hardlink) into data/{bucket}/{pid}/
  2. PyMOL 5 A pocket  = ``byres (ligand around 5)`` with waters+H removed  -> Pocket_5A.pdb
  3. obabel mol2 -> pdb (-d)  then RDKit mols (ligand, pocket)               -> {pid}_5A.rdkit
  4. mols2graphs (35-dim atom feats, intra covalent + inter <=5 A edges,
     lig/pocket ``split`` mask, pK label)                                   -> Graph_CheapNet-{pid}_5A.pyg

Writes data/{train,valid,test}/ + data/{train,valid,test}.csv (pdbid,-logKd/Ki)
and data/meta.json (counts, max node count, ligand/pocket size medians for the
model's DiffPool cluster counts). pK label = LP_PDBBind.csv ``value`` column,
identical to the GET baseline for cross-baseline comparability.

Run in the `cheapcross` conda env, e.g.:
    OMP_NUM_THREADS=1 nice -19 python make_data.py --split lp_edrscc_v2 --num_process 12
"""
import os
import sys
import json
import pickle
import argparse
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CHEAP_ROOT = os.path.dirname(HERE)
CROSS = os.path.join(CHEAP_ROOT, "cross_dataset")
sys.path.insert(0, CROSS)                                  # CheapNet's own utils
sys.path.insert(0, os.path.dirname(CHEAP_ROOT))
from datasource import LP_CSV as LP, SPLITS_DIR, STRUCT_BASES, data_dir  # noqa: E402
DATA = data_dir("cheapnet")
BUCKET = {"train": "train", "val": "valid", "test": "test"}   # voxbind split -> CheapNet dir

# Resolve obabel next to the running interpreter ($CONDA_PREFIX/bin) so it works
# even when the env's bin isn't on PATH (the cheappy wrapper sets LD_LIBRARY_PATH,
# not necessarily PATH). Falls back to a bare "obabel" lookup.
OBABEL = os.path.join(os.path.dirname(os.path.realpath(sys.executable)), "obabel")
if not os.path.exists(OBABEL):
    OBABEL = "obabel"


def resolve(pid):
    for b in STRUCT_BASES:
        d = os.path.join(b, pid)
        prot = os.path.join(d, f"{pid}_protein.pdb")
        mol2 = os.path.join(d, f"{pid}_ligand.mol2")
        if os.path.exists(prot) and os.path.exists(mol2):
            return prot, mol2
    return None, None


# ── per-process PyMOL instance (reused across a worker's complexes) ───────────
_PYMOL = None


def _init_worker():
    import torch
    torch.set_num_threads(1)
    global _PYMOL
    import pymol2
    _PYMOL = pymol2.PyMOL()
    _PYMOL.start()


def _make_pocket(prot_path, lig_path, out_path, distance):
    """Faithful port of preprocessing.generate_pocket for ONE complex."""
    cmd = _PYMOL.cmd
    cmd.reinitialize()
    cmd.load(prot_path, "prot")
    cmd.remove("resn HOH")
    cmd.load(lig_path, "lig")
    cmd.remove("hydrogens")
    cmd.select("Pocket", f"byres (lig around {distance})")
    cmd.save(out_path, "Pocket")
    cmd.delete("all")


def _make_rdkit(pid, cdir, distance):
    """Faithful port of preprocessing.generate_complex for ONE complex.

    RDKit's MolFromPDBFile RAISES OSError('Bad input file') on a malformed PDB
    (e.g. when obabel emits garbage) rather than returning None, so every parse is
    guarded — a bad complex becomes a skip, never a crash.
    """
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol2 = os.path.join(cdir, f"{pid}_ligand.mol2")
    lig_pdb = os.path.join(cdir, f"{pid}_ligand.pdb")
    rc = os.system(f"{OBABEL} {mol2} -O {lig_pdb} -d > /dev/null 2>&1")
    if rc != 0 or not os.path.exists(lig_pdb) or os.path.getsize(lig_pdb) == 0:
        return "obabel_fail"
    pocket_pdb = os.path.join(cdir, f"Pocket_{distance}A.pdb")
    try:
        ligand = Chem.MolFromPDBFile(lig_pdb, removeHs=True)
    except Exception as e:
        return f"ligand_read:{type(e).__name__}"
    if ligand is None:
        return "ligand_none"
    try:
        pocket = Chem.MolFromPDBFile(pocket_pdb, removeHs=True)
    except Exception as e:
        return f"pocket_read:{type(e).__name__}"
    if pocket is None:
        return "pocket_none"
    with open(os.path.join(cdir, f"{pid}_{distance}A.rdkit"), "wb") as f:
        pickle.dump((ligand, pocket), f)
    return "ok"


def _worker(task):
    """Build ONE complex. Fully guarded — any failure returns a status, never raises,
    so a single bad structure can't take down the multiprocessing Pool."""
    pid = task[0]
    try:
        return _worker_impl(task)
    except Exception as e:  # last-resort catch-all
        return {"pid": pid, "status": f"worker_error:{type(e).__name__}"}


def _worker_impl(task):
    pid, bucket_dir, prot_src, mol2_src, label, distance, graph_type = task
    from dataset_CheapNet import mols2graphs
    import torch
    cdir = os.path.join(bucket_dir, pid)
    os.makedirs(cdir, exist_ok=True)
    for src, name in ((prot_src, f"{pid}_protein.pdb"), (mol2_src, f"{pid}_ligand.mol2")):
        dst = os.path.join(cdir, name)
        if not os.path.lexists(dst):
            os.link(os.path.realpath(src), dst)
    prot = os.path.join(cdir, f"{pid}_protein.pdb")
    lig = os.path.join(cdir, f"{pid}_ligand.mol2")
    pocket_out = os.path.join(cdir, f"Pocket_{distance}A.pdb")
    try:
        _make_pocket(prot, lig, pocket_out, distance)
    except Exception as e:
        return {"pid": pid, "status": f"pocket_fail:{type(e).__name__}"}
    st = _make_rdkit(pid, cdir, distance)
    if st != "ok":
        return {"pid": pid, "status": st}
    complex_path = os.path.join(cdir, f"{pid}_{distance}A.rdkit")
    graph_path = os.path.join(cdir, f"{graph_type}-{pid}_{distance}A.pyg")
    try:
        mols2graphs(complex_path, label, graph_path, dis_threshold=distance)
    except Exception as e:
        return {"pid": pid, "status": f"graph_fail:{type(e).__name__}"}
    # record node counts (for DiffPool max_num + cluster-count medians)
    try:
        d = torch.load(graph_path)
        n_lig = int((d.split == 0).sum())
        n_pro = int((d.split == 1).sum())
    except Exception as e:
        return {"pid": pid, "status": f"reload_fail:{type(e).__name__}"}
    return {"pid": pid, "status": "ok", "n_lig": n_lig, "n_pro": n_pro,
            "n_total": n_lig + n_pro}


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="lp_edrscc_v2",
                    help="frozen split scheme name under voxbind/splits/ (e.g. lp_edrscc_v2, lp_edrscc_v2_cl1)")
    ap.add_argument("--out_dir", default=None,
                    help="root for {train,valid,test}/ dirs + csvs (default task1-affinity_regression/baselines/data/cheapnet/data_<split>)")
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--graph_type", default="Graph_CheapNet")
    ap.add_argument("--num_process", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only first N pids")
    ap.add_argument("--pids_file", default="",
                    help="optional newline-delimited pid subset to build")
    args = ap.parse_args()

    split_csv = os.path.join(SPLITS_DIR, f"{args.split}.csv")
    args.out_dir = args.out_dir or os.path.join(DATA, f"data_{args.split}")
    sp = pd.read_csv(split_csv)
    sp["pid"] = sp["pid"].astype(str).str.lower()
    lp = pd.read_csv(LP).rename(columns={"Unnamed: 0": "pid", "value": "pK"})
    lp["pid"] = lp["pid"].astype(str).str.lower()
    pk = dict(zip(lp["pid"], lp["pK"]))

    os.makedirs(args.out_dir, exist_ok=True)
    for b in ("train", "valid", "test"):
        os.makedirs(os.path.join(args.out_dir, b), exist_ok=True)

    rows = list(sp.itertuples(index=False))
    if args.pids_file:
        keep = {p.strip().lower() for p in open(args.pids_file) if p.strip()}
        rows = [r for r in rows if r.pid in keep]
    if args.limit:
        rows = rows[:args.limit]

    tasks, skipped = [], {}
    for r in rows:
        pid, split = r.pid, r.split
        if pid not in pk or not np.isfinite(pk[pid]):
            skipped[pid] = "no_label"; continue
        prot, mol2 = resolve(pid)
        if prot is None:
            skipped[pid] = "no_structure"; continue
        bucket_dir = os.path.join(args.out_dir, BUCKET[split])
        tasks.append((pid, bucket_dir, prot, mol2, float(pk[pid]), args.distance, args.graph_type))

    print(f"[{args.split}] {len(tasks)} complexes to build "
          f"({len(skipped)} pre-skipped: {dict(Counter(skipped.values()))}); "
          f"num_process={args.num_process}", flush=True)

    results = []
    with mp.Pool(args.num_process, initializer=_init_worker) as pool:
        for i, res in enumerate(pool.imap_unordered(_worker, tasks, chunksize=4)):
            results.append(res)
            if (i + 1) % 250 == 0:
                ok = sum(1 for x in results if x["status"] == "ok")
                print(f"  {i+1}/{len(tasks)}  ok={ok}", flush=True)

    # split lookup for writing per-bucket csvs
    split_of = dict(zip(sp["pid"], sp["split"]))
    ok_by_bucket = {"train": [], "valid": [], "test": []}
    fails = dict(skipped)
    n_lig, n_pro, n_tot = [], [], []
    for res in results:
        pid = res["pid"]
        if res["status"] != "ok":
            fails[pid] = res["status"]; continue
        ok_by_bucket[BUCKET[split_of[pid]]].append(pid)
        n_lig.append(res["n_lig"]); n_pro.append(res["n_pro"]); n_tot.append(res["n_total"])

    for bucket in ("train", "valid", "test"):
        pids = sorted(ok_by_bucket[bucket])
        df = pd.DataFrame({"pdbid": pids, "-logKd/Ki": [pk[p] for p in pids]})
        csv_out = os.path.join(args.out_dir, f"{bucket}.csv")
        df.to_csv(csv_out, index=False)
        print(f"{bucket}: {len(pids)} -> {csv_out}")

    # meta: node-count stats drive DiffPool max_num + cluster counts in training
    def q(a):
        a = np.array(a) if a else np.array([0])
        return [int(np.percentile(a, p)) for p in (0, 25, 50, 75, 100)]
    # train-set medians for cluster counts (like CheapNet's q_i=2 median choice)
    tr = [r for r in results if r["status"] == "ok" and split_of[r["pid"]] == "train"]
    med_lig = int(np.median([r["n_lig"] for r in tr])) if tr else 28
    med_pro = int(np.median([r["n_pro"] for r in tr])) if tr else 156
    meta = {
        "split": args.split,
        "distance": args.distance,
        "graph_type": args.graph_type,
        "counts": {b: len(ok_by_bucket[b]) for b in ("train", "valid", "test")},
        "n_built": len(n_tot),
        "n_failed": len(fails),
        "max_nodes_total": int(max(n_tot)) if n_tot else 0,
        "quantiles_all": {"lig": q(n_lig), "pro": q(n_pro), "total": q(n_tot)},
        "num_clusters_train_median": [med_lig, med_pro],
        "failures": dict(Counter(fails.values())),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(args.out_dir, "make_data_fails.json"), "w") as f:
        json.dump(fails, f, indent=2)
    print(f"\nbuilt={meta['n_built']} failed={meta['n_failed']} "
          f"max_nodes_total={meta['max_nodes_total']} "
          f"num_clusters(train median lig,pro)={meta['num_clusters_train_median']}")
    print(f"failure breakdown: {meta['failures']}")
    print(f"meta -> {os.path.join(args.out_dir, 'meta.json')}")


if __name__ == "__main__":
    main()
