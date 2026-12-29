"""make_casf_data.py — build CASF-2016 test bucket for CheapNet.

Reads voxbind/splits/casf2016_eval.csv (214 entries: pid, in_v2train, pK).
For each pid:
  - If the graph already exists in data_lp_edrscc_v2/{train,valid,test}/{pid}/
    -> hardlink the whole complex dir into data_casf214/{pid}/  (avoid rebuild)
  - Else build fresh from structures (PyMOL pocket + obabel + RDKit + mols2graphs)

Writes:
  data_casf214/casf214.csv          (pdbid, -logKd/Ki, in_v2train)
  data_casf214/meta_casf214.json    (counts, max_nodes, num_clusters)
  data_casf214/<pid>/               (per-complex dir with *.pyg graph)

Run in `cheapcross` env via cheappy:
    OMP_NUM_THREADS=1 nice -19 bash cheappy make_casf_data.py
"""
import os, sys, json, pickle, argparse

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CHEAP_ROOT = os.path.dirname(HERE)
CROSS = os.path.join(CHEAP_ROOT, "cross_dataset")
sys.path.insert(0, CROSS)
sys.path.insert(0, os.path.dirname(CHEAP_ROOT))
from datasource import CASF_CSV, STRUCT_BASES, data_dir  # noqa: E402
DATA = data_dir("cheapnet")

V2_DATA = os.path.join(DATA, "data_lp_edrscc_v2")
V2_BUCKETS = ["train", "valid", "test"]

OBABEL = os.path.join(os.path.dirname(os.path.realpath(sys.executable)), "obabel")
if not os.path.exists(OBABEL):
    OBABEL = "obabel"

GRAPH_TYPE = "Graph_CheapNet"
DISTANCE = 5

_PYMOL = None


def _init_worker():
    import torch
    torch.set_num_threads(1)
    global _PYMOL
    import pymol2
    _PYMOL = pymol2.PyMOL()
    _PYMOL.start()


def resolve_struct(pid):
    for b in STRUCT_BASES:
        d = os.path.join(b, pid)
        prot = os.path.join(d, f"{pid}_protein.pdb")
        mol2 = os.path.join(d, f"{pid}_ligand.mol2")
        if os.path.exists(prot) and os.path.exists(mol2):
            return prot, mol2
    return None, None


def find_in_v2(pid):
    """Return the complex dir in data_lp_edrscc_v2 if the graph exists, else None."""
    for bk in V2_BUCKETS:
        d = os.path.join(V2_DATA, bk, pid)
        g = os.path.join(d, f"{GRAPH_TYPE}-{pid}_{DISTANCE}A.pyg")
        if os.path.exists(g):
            return d
    return None


def _make_pocket(prot_path, lig_path, out_path, distance):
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
    from rdkit import Chem, RDLogger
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


def _build_fresh_worker(task):
    pid, out_dir, prot_src, mol2_src, label = task
    try:
        return _build_fresh_impl(pid, out_dir, prot_src, mol2_src, label)
    except Exception as e:
        return {"pid": pid, "status": f"worker_error:{type(e).__name__}"}


def _build_fresh_impl(pid, out_dir, prot_src, mol2_src, label):
    from dataset_CheapNet import mols2graphs
    import torch
    cdir = os.path.join(out_dir, pid)
    os.makedirs(cdir, exist_ok=True)
    for src, name in ((prot_src, f"{pid}_protein.pdb"), (mol2_src, f"{pid}_ligand.mol2")):
        dst = os.path.join(cdir, name)
        if not os.path.lexists(dst):
            os.link(os.path.realpath(src), dst)
    pocket_out = os.path.join(cdir, f"Pocket_{DISTANCE}A.pdb")
    try:
        _make_pocket(os.path.join(cdir, f"{pid}_protein.pdb"),
                     os.path.join(cdir, f"{pid}_ligand.mol2"),
                     pocket_out, DISTANCE)
    except Exception as e:
        return {"pid": pid, "status": f"pocket_fail:{type(e).__name__}"}
    st = _make_rdkit(pid, cdir, DISTANCE)
    if st != "ok":
        return {"pid": pid, "status": st}
    complex_path = os.path.join(cdir, f"{pid}_{DISTANCE}A.rdkit")
    graph_path = os.path.join(cdir, f"{GRAPH_TYPE}-{pid}_{DISTANCE}A.pyg")
    try:
        mols2graphs(complex_path, label, graph_path, dis_threshold=DISTANCE)
    except Exception as e:
        return {"pid": pid, "status": f"graph_fail:{type(e).__name__}"}
    try:
        d = torch.load(graph_path)
        n_lig = int((d.split == 0).sum())
        n_pro = int((d.split == 1).sum())
    except Exception as e:
        return {"pid": pid, "status": f"reload_fail:{type(e).__name__}"}
    return {"pid": pid, "status": "ok", "n_lig": n_lig, "n_pro": n_pro,
            "n_total": n_lig + n_pro}


def main():
    import shutil
    import multiprocessing as mp
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(DATA, "data_casf214"))
    ap.add_argument("--num_process", type=int, default=8)
    ap.add_argument("--casf_csv", default=CASF_CSV)
    args = ap.parse_args()

    casf = pd.read_csv(args.casf_csv)
    casf["pid"] = casf["pid"].astype(str).str.lower()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    to_build = []
    skipped = {}

    for _, row in casf.iterrows():
        pid = row["pid"]
        pk = float(row["pK"])

        # Check if already built in v2
        v2_dir = find_in_v2(pid)
        if v2_dir is not None:
            # hardlink the complex dir into our casf output dir
            dst = os.path.join(args.out_dir, pid)
            if not os.path.lexists(dst):
                shutil.copytree(v2_dir, dst, copy_function=os.link)
            rows.append({"pid": pid, "pK": pk, "in_v2train": int(row["in_v2train"]), "source": "v2_hardlink"})
        else:
            prot, mol2 = resolve_struct(pid)
            if prot is None:
                skipped[pid] = "no_structure"
                continue
            to_build.append((pid, args.out_dir, prot, mol2, pk))
            rows.append({"pid": pid, "pK": pk, "in_v2train": int(row["in_v2train"]), "source": "fresh_build"})

    print(f"CASF-2016: {len(casf)} total, "
          f"{len(casf) - len(to_build) - len(skipped)} from v2 hardlinks, "
          f"{len(to_build)} fresh builds, {len(skipped)} skipped", flush=True)

    fresh_results = []
    if to_build:
        print(f"Building {len(to_build)} fresh complexes ...", flush=True)
        with mp.Pool(args.num_process, initializer=_init_worker) as pool:
            for res in pool.imap_unordered(_build_fresh_worker, to_build, chunksize=1):
                fresh_results.append(res)
                print(f"  {res['pid']} -> {res['status']}", flush=True)
        # Remove failed from rows
        failed_pids = {r["pid"] for r in fresh_results if r["status"] != "ok"}
        for pid in failed_pids:
            skipped[pid] = next(r["status"] for r in fresh_results if r["pid"] == pid)
        rows = [r for r in rows if r["pid"] not in failed_pids]

    # Write casf214.csv (pdbid, -logKd/Ki columns matching GraphDataset expectations)
    df_out = pd.DataFrame([{"pdbid": r["pid"], "-logKd/Ki": r["pK"],
                             "in_v2train": r["in_v2train"]} for r in rows])
    csv_out = os.path.join(args.out_dir, "casf214.csv")
    df_out.to_csv(csv_out, index=False)

    # Gather node counts for built graphs
    n_lig_all, n_pro_all, n_tot_all = [], [], []
    for r in rows:
        pid = r["pid"]
        g = os.path.join(args.out_dir, pid, f"{GRAPH_TYPE}-{pid}_{DISTANCE}A.pyg")
        if os.path.exists(g):
            try:
                d = torch.load(g)
                n_lig_all.append(int((d.split == 0).sum()))
                n_pro_all.append(int((d.split == 1).sum()))
                n_tot_all.append(int(d.split.shape[0]))
            except Exception:
                pass

    # Load v2 meta for cluster counts (train-split medians)
    v2_meta = json.load(open(os.path.join(V2_DATA, "meta.json")))

    meta = {
        "source": "casf2016_eval",
        "n_total": len(rows),
        "n_skipped": len(skipped),
        "n_in_v2train": int(df_out["in_v2train"].sum()),
        "n_nontrain": int((df_out["in_v2train"] == 0).sum()),
        "distance": DISTANCE,
        "graph_type": GRAPH_TYPE,
        "max_nodes_total": int(max(n_tot_all)) if n_tot_all else 0,
        "num_clusters_train_median": v2_meta["num_clusters_train_median"],
        "failures": skipped,
    }
    with open(os.path.join(args.out_dir, "meta_casf214.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDone: {len(rows)} complexes ready in {args.out_dir}")
    print(f"  in_v2train=1 (leaky): {meta['n_in_v2train']}")
    print(f"  in_v2train=0 (nontrain): {meta['n_nontrain']}")
    print(f"  skipped: {len(skipped)} -> {skipped}")
    print(f"  CSV -> {csv_out}")


if __name__ == "__main__":
    main()
