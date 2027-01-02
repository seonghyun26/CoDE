"""Check a split for complexes whose ligand is covalently bonded to the receptor.

The six affinity test sets are built as non-covalent by `make_splits.py`, which
takes the `covalent` column of `ed_rscc_split.csv` from LP-PDBBind. That column
is an inherited annotation rather than a measurement, and it misses some entries
(seonghyun26/CoDE#2, THGLab/LP-PDBBind#8). This script measures the deposited
coordinates instead, so the question can be answered from the archive.

It reads only; it changes no split and imports nothing from this repository.

    python covalent_check.py lp_edrscc_v2.csv --split test -o found.csv

Needs `gemmi` (pip install gemmi) and network access to the wwPDB archive.

Method, in five lines:
  * for every non-polymer component, every heavy-atom distance to a protein
    side-chain nucleophile under 2.45 A;
  * pairs in different non-blank alternate conformations are skipped;
  * a contact counts only if the distance falls inside the MAXIT single-bond
    window for that element pair (the wwPDB's own processing windows, below);
  * the nucleophile must sit in a polymer chain of at least MIN_RECEPTOR
    residues, so a bicyclic peptide's own crosslink is not counted as a
    protein-ligand bond;
  * bond records are matched on the `_struct_conn` AUTH fields, not the label
    fields, otherwise every recorded disulfide comes back as a finding;
  * if two heavy atoms of one ligand copy crowd the same nucleophile atom, that
    is an alternate conformation lying on the side chain rather than a bond, and
    it is reported as `conformer_overlap` instead.

Glycosylation (a sugar's anomeric carbon on Asn ND2, Ser OG or Thr OG1) is
reported separately: it is a modification of the protein, not the ligand.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
import urllib.request
from collections import defaultdict

try:
    import gemmi
except ImportError:  # pragma: no cover
    sys.exit("this script needs gemmi: pip install gemmi")

# MAXIT single-bond windows: (lower, upper, probe line).
# Published in https://doi.org/10.5281/zenodo.24295881
WINDOWS = {
    frozenset(("C", "S")): (1.55, 2.00, 2.01),
    frozenset(("C", "O")): (1.10, 1.55, 1.63),
    frozenset(("C", "N")): (1.20, 1.60, 1.67),
    frozenset(("B", "O")): (1.20, 1.65, 1.72),
    frozenset(("B", "N")): (1.20, 1.65, 1.76),
    frozenset(("S", "S")): (1.85, 2.20, 2.28),
    frozenset(("O", "P")): (1.40, 1.75, 1.96),
    frozenset(("N", "P")): (1.54, 1.77, 2.00),
    frozenset(("O", "S")): (1.35, 1.80, 1.90),
    frozenset(("N", "S")): (1.45, 1.90, 1.94),
    frozenset(("C", "SE")): (1.75, 2.15, 2.14),
}

NUCLEOPHILES = {
    ("CYS", "SG"), ("SER", "OG"), ("THR", "OG1"), ("LYS", "NZ"), ("TYR", "OH"),
    ("HIS", "ND1"), ("HIS", "NE2"), ("MET", "SD"), ("SEC", "SE"),
    ("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2"),
    ("ASN", "ND2"), ("GLN", "NE2"), ("TRP", "NE1"),
    ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"),
}

GLYCANS = {
    "NAG", "NDG", "NGA", "A2G", "BMA", "MAN", "BGC", "GLC", "GAL", "GLA",
    "FUC", "FUL", "XYL", "XYP", "XYS", "SIA", "NAN", "NEU", "RAM", "RIB",
    "GCU", "IDS", "SGN", "BDP", "MUB", "MUR", "KDO", "GCS", "GLP",
}
GLYCO_ACCEPTORS = {("ASN", "ND2"), ("SER", "OG"), ("THR", "OG1")}

WATERS = {"HOH", "DOD", "WAT"}
SEARCH_RADIUS = 2.45
MIN_RECEPTOR = 40          # a shorter polymer chain is part of the ligand
ARCHIVE = ("https://files.wwpdb.org/pub/pdb/data/structures/divided/mmCIF/"
           "{mid}/{pid}.cif.gz")

FIELDS = [
    "entry", "split", "ligand_ccd", "ligand_chain", "ligand_seq", "ligand_atom",
    "protein_chain", "protein_residue", "protein_seq", "protein_atom",
    "distance_A", "element_pair", "window_lower", "window_upper",
    "bond_record", "category",
]


def fetch(pid: str, cache: str) -> str:
    """Return the current mmCIF text for one entry, caching it on disk."""
    path = os.path.join(cache, pid + ".cif.gz")
    if not (os.path.exists(path) and os.path.getsize(path) > 500):
        url = ARCHIVE.format(mid=pid[1:3], pid=pid)
        request = urllib.request.Request(
            url, headers={"User-Agent": "covalent_check/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            data = response.read()
        if len(data) < 500:
            raise IOError("short body for %s" % pid)
        tmp = path + ".part"
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    with gzip.open(path, "rt", errors="replace") as handle:
        return handle.read()


def recorded_bonds(block) -> dict:
    """Bond records keyed on the AUTH fields, as a frozenset of both partners."""
    table = block.find("_struct_conn.", [
        "conn_type_id",
        "ptnr1_auth_asym_id", "ptnr1_auth_comp_id",
        "ptnr1_auth_seq_id", "ptnr1_label_atom_id",
        "ptnr2_auth_asym_id", "ptnr2_auth_comp_id",
        "ptnr2_auth_seq_id", "ptnr2_label_atom_id"])
    out = {}
    for row in table:
        first = (row.str(1), row.str(2), row.str(3), row.str(4))
        second = (row.str(5), row.str(6), row.str(7), row.str(8))
        out[frozenset((first, second))] = row.str(0)
    return out


def polymer_lengths(model) -> dict:
    """Residues per author chain. gemmi gives one chain object per name for the
    polymer, the het groups and the waters, so take the longest of each name."""
    lengths = defaultdict(int)
    for chain in model:
        n = sum(1 for residue in chain if residue.het_flag == "A")
        lengths[chain.name] = max(lengths[chain.name], n)
    return lengths


def scan(pid: str, split: str, cache: str) -> list:
    text = fetch(pid, cache)
    block = gemmi.cif.read_string(text).sole_block()
    structure = gemmi.make_structure_from_block(block)
    structure.setup_entities()
    model = structure[0]

    records = recorded_bonds(block)
    lengths = polymer_lengths(model)

    nucleophiles, ligands = [], defaultdict(list)
    for chain in model:
        for residue in chain:
            is_het = residue.het_flag == "H" and residue.name not in WATERS
            for atom in residue:
                if atom.element == gemmi.Element("H"):
                    continue
                item = (atom, chain.name, residue.name, str(residue.seqid.num))
                if is_het:
                    ligands[(chain.name, residue.name, str(residue.seqid.num))].append(item)
                elif residue.het_flag == "A" and (residue.name, atom.name) in NUCLEOPHILES:
                    nucleophiles.append(item)

    found = []
    for atoms in ligands.values():
        for lig_atom, lig_chain, lig_comp, lig_seq in atoms:
            for nuc_atom, nuc_chain, nuc_comp, nuc_seq in nucleophiles:
                if (lig_atom.altloc and nuc_atom.altloc
                        and lig_atom.altloc != nuc_atom.altloc):
                    continue
                distance = lig_atom.pos.dist(nuc_atom.pos)
                if distance > SEARCH_RADIUS:
                    continue
                pair = frozenset((lig_atom.element.name.upper(),
                                  nuc_atom.element.name.upper()))
                window = WINDOWS.get(pair)
                if window is None or not window[0] <= distance <= window[1]:
                    continue
                # Two heavy atoms of one ligand copy cannot both be bonded to
                # the same nucleophile atom. When that happens it is an
                # alternate conformation of the ligand lying on the side chain,
                # not a bond. 4JFK is the clear case: a ligand nitrogen sits
                # 0.22 A from Lys121 NZ, and its neighbours then fall inside
                # the C-N window. A ligand and pocket RSCC bar misses this.
                crowd_cut = 2.25 if nuc_atom.element.name.upper() == "S" else 1.90
                crowd = sum(1 for other, _, _, _ in atoms
                            if not (other.altloc and nuc_atom.altloc
                                    and other.altloc != nuc_atom.altloc)
                            and other.pos.dist(nuc_atom.pos) <= crowd_cut)
                if crowd > 1:
                    category = "conformer_overlap"
                elif lengths.get(nuc_chain, 0) < MIN_RECEPTOR:
                    category = "ligand_internal"
                elif (lig_comp in GLYCANS and lig_atom.name in ("C1", "C2")
                      and (nuc_comp, nuc_atom.name) in GLYCO_ACCEPTORS):
                    category = "glycosylation"
                else:
                    category = "receptor_bond"
                key = frozenset((
                    (nuc_chain, nuc_comp, nuc_seq, nuc_atom.name),
                    (lig_chain, lig_comp, lig_seq, lig_atom.name)))
                found.append({
                    "entry": pid.upper(), "split": split,
                    "ligand_ccd": lig_comp, "ligand_chain": lig_chain,
                    "ligand_seq": lig_seq, "ligand_atom": lig_atom.name,
                    "protein_chain": nuc_chain, "protein_residue": nuc_comp,
                    "protein_seq": nuc_seq, "protein_atom": nuc_atom.name,
                    "distance_A": round(distance, 3),
                    "element_pair": "%s-%s" % (lig_atom.element.name,
                                               nuc_atom.element.name),
                    "window_lower": window[0], "window_upper": window[1],
                    "bond_record": records.get(key, "none"),
                    "category": category,
                })

    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("split_csv", help="a committed pid,split manifest")
    parser.add_argument("--split", default="test",
                        help="which split to check, or 'all' (default: test)")
    parser.add_argument("-o", "--out", default="covalent_receptor_bonds.csv")
    parser.add_argument("--cache", default=".covalent_check_cache")
    args = parser.parse_args(argv)

    os.makedirs(args.cache, exist_ok=True)
    with open(args.split_csv, newline="") as handle:
        rows = list(csv.DictReader(handle))
    wanted = [(r["pid"].strip().lower(), r.get("split", "").strip().lower())
              for r in rows
              if args.split == "all" or r.get("split", "").strip().lower() == args.split]
    print("%d entries to check from %s" % (len(wanted), args.split_csv))

    found, failed = [], []
    for n, (pid, split) in enumerate(wanted, 1):
        try:
            found.extend(scan(pid, split, args.cache))
        except Exception as exc:                      # noqa: BLE001
            failed.append((pid, "%s: %s" % (type(exc).__name__, exc)))
        if n % 100 == 0:
            print("  %d/%d" % (n, len(wanted)), flush=True)

    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(found)

    by_category = defaultdict(set)
    for row in found:
        by_category[row["category"]].add(row["entry"])
    print("\nchecked %d, parsed %d, failed %d"
          % (len(wanted), len(wanted) - len(failed), len(failed)))
    for pid, why in failed:
        print("  FAILED %s %s" % (pid, why))
    for category in ("receptor_bond", "glycosylation", "ligand_internal",
                     "conformer_overlap"):
        entries = sorted(by_category.get(category, ()))
        print("%-16s %3d entries  %s" % (category, len(entries), " ".join(entries)))
    unrecorded = sorted({r["entry"] for r in found
                         if r["category"] == "receptor_bond"
                         and r["bond_record"] == "none"})
    print("of the receptor bonds, %d carry no bond record: %s"
          % (len(unrecorded), " ".join(unrecorded)))
    print("wrote %s (%d rows)" % (args.out, len(found)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
