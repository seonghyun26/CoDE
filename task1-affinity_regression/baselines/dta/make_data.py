"""make_data.py — build (pid, seq, smiles, pK) CSVs for the seq+SMILES DTA baselines
(DeepDTA / GraphDTA / MolTrans / PLAPT) on lp_edrscc_v2 and the CASF-2016 core set, whose
seq, SMILES and pK come straight from LP_PDBBind.csv (seq/smiles/value columns).

Writes task1-affinity_regression/baselines/data/dta/{v2_train,v2_val,v2_test,casf}.csv  (cols: pid,seq,smiles,pK)
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from datasource import CASF_CSV, LP_CSV, data_dir, split_csv  # noqa: E402
OUT = Path(data_dir("dta"))
V2_SPLIT = split_csv("lp_edrscc_v2")


def build_v2():
    split = {r["pid"].lower(): r["split"] for r in csv.DictReader(open(V2_SPLIT))}
    rows = {"train": [], "val": [], "test": []}
    n_skip = 0
    for r in csv.DictReader(open(LP_CSV)):
        pid = str(r[""]).lower()          # pdb_id is the unnamed first column ("header" col = category)
        sp = split.get(pid)
        if sp not in rows:
            continue
        seq, smi, pk = r.get("seq", ""), r.get("smiles", ""), r.get("value", "")
        if not (seq and smi and pk):
            n_skip += 1; continue
        rows[sp].append((pid, seq, smi, float(pk)))
    for sp, rr in rows.items():
        with open(OUT / f"v2_{sp}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["pid", "seq", "smiles", "pK"]); w.writerows(rr)
        print(f"v2_{sp}: {len(rr)}")
    if n_skip:
        print(f"  (skipped {n_skip} v2 rows missing seq/smiles/value)")


def build_casf():
    """CASF-2016 core (214) — seq/SMILES/pK straight from LP (all 214 present)."""
    lp = {str(r[""]).lower(): r for r in csv.DictReader(open(LP_CSV))}
    rr, fails = [], []
    for r in csv.DictReader(open(CASF_CSV)):
        pid = r["pid"].lower(); pk = float(r["pK"])
        row = lp.get(pid)
        if row and row["seq"] and row["smiles"]:
            rr.append((pid, row["seq"], row["smiles"], pk))
        else:
            fails.append(pid)
    with open(OUT / "casf.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pid", "seq", "smiles", "pK"]); w.writerows(rr)
    print(f"casf: {len(rr)} ok, {len(fails)} fail")


if __name__ == "__main__":
    build_v2()
    build_casf()
