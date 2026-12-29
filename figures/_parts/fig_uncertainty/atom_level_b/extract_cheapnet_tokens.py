"""Extract per-atom protein-pocket embeddings from the public CheapNet (ICLR 2025)
cross-dataset checkpoint (trained on the GIGN PDBbind-v2016 split).

Preprocessing mirrors src/cross_dataset/preprocessing.py + dataset_CheapNet.py:
  pocket  = PyMOL `byres <ligand> around 5` on H-stripped, HOH-removed protein
            (re-implemented in numpy: PyMOL needs libGL, unavailable here)
  ligand  = `obabel {pid}_ligand.mol2 -O ligand.pdb -d` -> RDKit MolFromPDBFile(removeHs=True)
  pocket  -> RDKit MolFromPDBFile(removeHs=True)
  graph   = mols2graph / inter_graph exactly as in dataset_CheapNet.py (imported).

Tokens = output of GIGNBlock3 (256-d), i.e. the last atom-level state; it is the
input to both DiffPool branches (cluster assignment gnn_p and cluster feature gnn_e).
Also stored: the protein DiffPool (diffpool2) soft-assignment probabilities [n,156].

Usage, with cwd = exps/task1/_shared/260923_atom_level_b:
  python <this file> [--variant pocket5A|fullpocket] [--nproc 10]
"""
import argparse, os, sys, time, subprocess, tempfile, hashlib
import numpy as np, pandas as pd

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
# cheapnet/ under the working directory holds the CheapNet checkout (src/), GIGN's split files (gign/)
# and this script's outputs.
WORK = os.path.abspath("cheapnet")
SRC = os.path.join(WORK, "src", "cross_dataset")
sys.path.insert(0, SRC)

STRUCT = os.path.join(REPO, "dataset", "data", "pdbbind", "structures", "pbpp-2020")
PID_CSV = os.path.join(REPO, "figures", "fig-uncertainty", "representation", "oof-predictions.csv")
# Open Babel 3.1.0 from the voxbind env (upstream env pins 3.0.0); the venv's pip openbabel-wheel lacks libXrender.
# Run from a system-site-packages venv over that env, sys.base_prefix is the env itself.
OBABEL = os.environ.get("OBABEL", os.path.join(sys.base_prefix, "bin", "obabel"))
CKPTS = sorted(
    os.path.join(SRC, "Cross_best_models", r, "model", f)
    for r in ("repeat0", "repeat1", "repeat2")
    for f in os.listdir(os.path.join(SRC, "Cross_best_models", r, "model"))
)
TOKEN_CKPT = [c for c in CKPTS if "repeat0" in c][0]  # best valid RMSE (1.1860)
DIST = 5.0


def pdb_atom_lines(path):
    out = []
    with open(path) as f:
        for ln in f:
            if ln.startswith(("ATOM", "HETATM")):
                out.append(ln.rstrip("\n"))
    return out


def element_of(ln):
    el = ln[76:78].strip()
    if not el:  # fall back to atom name
        el = ln[12:14].strip().lstrip("0123456789")
    return el.upper()


def res_key(ln):
    # PyMOL residue identity: segi, chain, resn, resi (incl. icode)
    return (ln[72:76], ln[21], ln[17:20], ln[22:27])


def mol2_heavy_coords(path):
    xyz, in_atoms = [], False
    with open(path) as f:
        for ln in f:
            if ln.startswith("@<TRIPOS>"):
                in_atoms = ln.startswith("@<TRIPOS>ATOM")
                continue
            if in_atoms and ln.strip():
                t = ln.split()
                el = t[5].split(".")[0].upper()
                if el not in ("H",):
                    xyz.append([float(t[2]), float(t[3]), float(t[4])])
    return np.asarray(xyz)


# PyMOL guesses formal charges from the explicit hydrogens of the H-containing input and
# writes them (cols 79-80) when saving Pocket_5A.pdb; RDKit then reads them. Rules below were
# derived from, and validated against, the authors' preprocessed graphs (check_vs_upstream_graphs.py):
# (resname, atom name, #H bonded in the input file) -> formal charge.
PYMOL_CHARGES = {("ASP", "OD2", 0): "1-", ("GLU", "OE2", 0): "1-", ("LYS", "NZ", 3): "1+",
                 ("ARG", "NH1", 2): "1+", ("*", "OXT", 0): "1-"}


def xyz_of(lines):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines]).reshape(-1, 3)


def build_pocket_pdb(pid, variant, tmpdir):
    """Write the pocket PDB (CheapNet-style) and return its path."""
    raw = [l for l in pdb_atom_lines(os.path.join(STRUCT, pid, f"{pid}_pocket.pdb")) if l[17:20] != "HOH"]
    hx = xyz_of([l for l in raw if element_of(l) in ("H", "D")])
    lines = []
    for l in raw:
        if element_of(l) in ("H", "D"):
            continue
        nh = int((np.linalg.norm(hx - xyz_of([l])[0], axis=1) < 1.25).sum()) if len(hx) else 0
        resn, name = l[17:20].strip(), l[12:16].strip()
        chg = PYMOL_CHARGES.get((resn, name, nh)) or PYMOL_CHARGES.get(("*", name, nh)) or "  "
        lines.append(l[:78].ljust(78) + chg)
    if variant == "pocket5A":
        lig = mol2_heavy_coords(os.path.join(STRUCT, pid, f"{pid}_ligand.mol2"))
        xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])
        d = np.sqrt(((xyz[:, None, :] - lig[None, :, :]) ** 2).sum(-1)).min(1)
        keep_res = {res_key(l) for l, di in zip(lines, d) if di <= DIST}
        lines = [l for l in lines if res_key(l) in keep_res]
    p = os.path.join(tmpdir, f"{pid}_pocket_{variant}.pdb")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\nEND\n")
    return p


def work(args):
    pid, variant = args
    import torch
    torch.set_num_threads(1)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from torch_geometric.data import Batch, Data
    import gemmi
    from dataset_CheapNet import mol2graph, inter_graph
    from CheapNet import CheapNet

    global _MODELS
    if "_MODELS" not in globals():
        _MODELS = []
        for c in CKPTS:
            m = CheapNet(35, 256)
            m.load_state_dict(torch.load(c, map_location="cpu", weights_only=True))
            m.eval()
            _MODELS.append((c, m))

    with tempfile.TemporaryDirectory() as td:
        pocket_path = build_pocket_pdb(pid, variant, td)
        lig_pdb = os.path.join(td, f"{pid}_ligand.pdb")
        subprocess.run([OBABEL, os.path.join(STRUCT, pid, f"{pid}_ligand.mol2"),
                            "-O", lig_pdb, "-d"], capture_output=True, text=True)
        ligand = Chem.MolFromPDBFile(lig_pdb, removeHs=True) if os.path.exists(lig_pdb) else None
        if ligand is None:
            return pid, None, "ligand_parse_fail"
        pocket = Chem.MolFromPDBFile(pocket_path, removeHs=True)
        if pocket is None:
            return pid, None, "pocket_parse_fail"

    nl, npk = ligand.GetNumAtoms(), pocket.GetNumAtoms()
    pos_l = torch.FloatTensor(ligand.GetConformers()[0].GetPositions())
    pos_p = torch.FloatTensor(pocket.GetConformers()[0].GetPositions())
    x_l, ei_l = mol2graph(ligand)
    x_p, ei_p = mol2graph(pocket)
    data = Data(x=torch.cat([x_l, x_p], 0),
                edge_index_intra=torch.cat([ei_l, ei_p + nl], -1),
                edge_index_inter=inter_graph(ligand, pocket, dis_threshold=DIST),
                y=torch.FloatTensor([0.0]), pos=torch.cat([pos_l, pos_p], 0),
                split=torch.cat([torch.zeros(nl), torch.ones(npk)], 0))

    preds, tokens, assign = [], None, None
    for c, m in _MODELS:
        cap = {}
        h1 = m.GIGNBlock3.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", o.detach()))
        h2 = m.diffpool2.register_forward_hook(lambda mod, i, o: cap.__setitem__("s", o[1].detach()))
        with torch.no_grad():
            pred = m(Batch.from_data_list([data.clone()])).item()
        h1.remove(); h2.remove()
        preds.append(pred)
        if c == TOKEN_CKPT:
            tokens = cap["x"][nl:].numpy()                    # protein atoms, order = RDKit pocket order
            s = cap["s"][0]                                    # [600, 156] softmaxed + masked
            n_in = min(nl + npk, s.shape[0])
            a = np.full((npk, s.shape[1]), np.nan, np.float32)
            a[: max(0, n_in - nl)] = s[nl:n_in].numpy()
            assign = a

    # map RDKit pocket atoms -> gemmi atoms of {pid}_pocket.pdb
    st = gemmi.read_structure(os.path.join(STRUCT, pid, f"{pid}_pocket.pdb"))
    gidx = {}
    n_heavy = n_heavy_nowat = 0
    for ch in st[0]:
        for res in ch:
            for at in res:
                if at.element.name in ("H", "D"):
                    continue
                n_heavy += 1
                if res.name != "HOH":
                    n_heavy_nowat += 1
                gidx.setdefault((ch.name, res.seqid.num, res.seqid.icode.strip(), at.name, at.altloc if at.altloc != "\0" else ""), []).append(
                    (res.name, np.array([at.pos.x, at.pos.y, at.pos.z])))
    conf = pocket.GetConformer().GetPositions()
    chain, resnum, icode, aname, resname, altloc, maxd = [], [], [], [], [], [], 0.0
    for i, at in enumerate(pocket.GetAtoms()):
        ri = at.GetPDBResidueInfo()
        key = (ri.GetChainId().strip(), ri.GetResidueNumber(), ri.GetInsertionCode().strip(),
               ri.GetName().strip(), ri.GetAltLoc().strip())
        cands = gidx.get(key)
        if not cands:
            return pid, None, f"map_fail:{key}"
        rn, gp = min(cands, key=lambda t: np.abs(t[1] - conf[i]).max())
        maxd = max(maxd, float(np.abs(gp - conf[i]).max()))
        chain.append(key[0]); resnum.append(key[1]); icode.append(key[2]); aname.append(key[3])
        resname.append(rn); altloc.append(key[4])
    rec = {
        "tokens": tokens.astype(np.float16),
        "assign": assign.astype(np.float16),
        "chain": np.array(chain), "resnum": np.array(resnum, dtype=int), "icode": np.array(icode),
        "atom_name": np.array(aname), "resname": np.array(resname), "altloc": np.array(altloc),
        "coords": conf.astype(np.float32),
    }
    stats = dict(n_lig=nl, n_tok=npk, n_heavy=n_heavy, n_heavy_nowat=n_heavy_nowat,
                 max_coord_diff=maxd, nan=bool(np.isnan(tokens).any()),
                 truncated_600=bool(nl + npk > 600),
                 **{f"pred_rep{k}": p for k, p in enumerate(preds)})
    return pid, (rec, stats), "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pocket5A", choices=["pocket5A", "fullpocket"])
    ap.add_argument("--nproc", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    pids = list(pd.read_csv(PID_CSV)["pid"].astype(str))
    if a.limit:
        pids = pids[: a.limit]
    t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.nproc) as pool:
        res = pool.map(work, [(p, a.variant) for p in pids], chunksize=4)
    data, rows, fails = {}, [], []
    for pid, out, status in res:
        if out is None:
            fails.append((pid, status)); print("FAIL", pid, status); continue
        data[pid] = out[0]; rows.append(dict(pid=pid, **out[1]))
    df = pd.DataFrame(rows)

    # split membership of the checkpoint (GIGN split = CheapNet cross-dataset split)
    gdir = os.path.join(WORK, "gign", "GIGN", "data")
    split = {}
    for s in ["test2019", "test2013", "test2016", "valid", "train"]:  # later wins
        for p in pd.read_csv(os.path.join(gdir, f"{s}.csv"))["pdbid"]:
            split[p] = s
    df["ckpt_split"] = df.pid.map(split).fillna("unseen")
    ytab = pd.read_csv(os.path.join(REPO, "figures", "fig-uncertainty", "affinity", "cl3-5seed", "per-complex.csv"))[["pid", "y_true"]]
    df = df.merge(ytab, on="pid", how="left")
    df["pred_ens"] = df[[c for c in df if c.startswith("pred_rep")]].mean(1)
    df["coverage"] = df.n_tok / df.n_heavy_nowat
    df.to_csv(os.path.join(WORK, f"per_complex_{a.variant}.csv"), index=False)

    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    meta = dict(
        model="CheapNet (ICLR 2025), cross_dataset variant, CheapNet(node_dim=35, hidden_dim=256)",
        repo="https://github.com/hyukjunlim/CheapNet",
        repo_commit=subprocess.run(["git", "-C", os.path.join(WORK, "src"), "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip(),
        token_checkpoint=os.path.relpath(TOKEN_CKPT, os.path.join(WORK, "src")),
        token_checkpoint_sha256=sha(TOKEN_CKPT),
        all_checkpoints={os.path.relpath(c, os.path.join(WORK, "src")): sha(c) for c in CKPTS},
        training_split="GIGN split: PDBbind v2016 general+refined minus core (train 11904 / valid 1000); "
                       "test2013 (107), test2016 core (285), test2019 holdout (4366)",
        layer="GIGNBlock3 output (atom level, 256-d) = input of DiffPool cluster assignment + features",
        assign="diffpool2 (protein) softmax cluster-assignment probs [n,156] from token checkpoint; NaN if node was dropped by max_num=600",
        variant=a.variant,
        pocket=("PyMOL-equivalent byres(ligand around 5 A) on H/HOH-stripped {pid}_pocket.pdb" if a.variant == "pocket5A"
                else "full {pid}_pocket.pdb (H/HOH stripped) -- NOT the training distribution"),
        token_order="RDKit MolFromPDBFile atom order of the written pocket file (= PDB line order, heavy atoms)",
        n_ok=len(data), fails=fails, ckpt_split_counts=df.ckpt_split.value_counts().to_dict(),
        runtime_s=round(time.time() - t0, 1),
    )
    pd.to_pickle({"data": data, "meta": meta},
                 os.path.join(WORK, "cheapnet_atom_tokens.pkl" if a.variant == "pocket5A"
                              else "cheapnet_atom_tokens_fullpocket.pkl"))

    from scipy.stats import spearmanr, pearsonr
    print(meta)
    print("ok", len(data), "fail", len(fails), "runtime", meta["runtime_s"])
    print("max coord diff", df.max_coord_diff.max(), "any NaN", df.nan.any(), "truncated>600", df.truncated_600.sum())
    print("coverage mean/median/min", df.coverage.mean(), df.coverage.median(), df.coverage.min())
    print("pooled coverage", df.n_tok.sum() / df.n_heavy_nowat.sum())
    for c in [c for c in df if c.startswith("pred_")]:
        print(c, "finite", np.isfinite(df[c]).all(), "spearman", spearmanr(df[c], df.y_true)[0], "pearson", pearsonr(df[c], df.y_true)[0])
    for s, g in df.groupby("ckpt_split"):
        print(f"  split={s:9s} n={len(g):4d} spearman(pred_rep0)={spearmanr(g.pred_rep0, g.y_true)[0]:.3f} ens={spearmanr(g.pred_ens, g.y_true)[0]:.3f}")


if __name__ == "__main__":
    main()
