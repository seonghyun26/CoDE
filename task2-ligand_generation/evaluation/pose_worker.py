"""PoseCheck and PoseBusters in a worker process.

`score_poses` writes a chunk of ligands to an SDF and runs this module on it in a separate process,
so that a UFF relaxation that hangs is cut off by the timeout:

    <python> -m evaluation.pose_worker --protein P.pdb --ligands L.sdf --out O.json --which posecheck,posebusters

The worker uses the running interpreter when it has the pose tools (the voxeval environment:
posecheck 1.3.1, posebusters 0.6.5, prolif, reduce), else the sibling `voxeval` environment; --pose-python overrides both.

The worker writes one {"posecheck": ..., "posebusters": ...} record per SDF record, in order. Poses
are scored as written, without relaxation.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

TASK2 = Path(__file__).resolve().parents[1]


def _pose_python() -> str:
    """--pose-python, else this interpreter if it has the pose tools, else the sibling `voxeval` env."""
    import importlib.util
    if all(importlib.util.find_spec(m) for m in ("posecheck", "posebusters")):
        return sys.executable
    return str(Path(sys.executable).parents[2] / "voxeval" / "bin" / "python")


TOOLS = ("posecheck", "posebusters")


def score_poses(mols: List, protein_pdb, which: Sequence[str] = TOOLS, tmp_dir=None,
                chunk: int = 20, timeout: float = 600, strain_timeout: float = 60,
                python: Optional[str] = None) -> List[Dict]:
    """Pose records aligned with `mols`. A failed chunk records its error and the others are kept."""
    python = python or _pose_python()
    if not os.path.isfile(python):
        reason = "no python with posecheck and posebusters: {} (use voxeval or pass --pose-python)".format(python)
        return [{t: {"error": reason} for t in which} for _ in mols]
    from rdkit import Chem

    out: List[Dict] = []
    for start in range(0, len(mols), chunk):
        part = mols[start:start + chunk]
        tmp = Path(tempfile.mkdtemp(prefix="pose_", dir=str(tmp_dir) if tmp_dir else None))
        try:
            with Chem.SDWriter(str(tmp / "ligands.sdf")) as writer:
                for m in part:
                    writer.write(m)
            env = dict(os.environ, PYTHONPATH=str(TASK2),
                       PATH=os.pathsep.join([str(Path(python).parent), os.environ.get("PATH", "")]))
            proc = subprocess.run(
                [python, "-m", "evaluation.pose_worker", "--protein", str(Path(protein_pdb).resolve()),
                 "--ligands", str(tmp / "ligands.sdf"), "--out", str(tmp / "out.json"),
                 "--which", ",".join(which), "--strain-timeout", str(strain_timeout)],
                cwd=str(TASK2), env=env, capture_output=True, text=True, timeout=timeout)
            if proc.returncode != 0 or not (tmp / "out.json").exists():
                raise RuntimeError("worker rc={}: {}".format(
                    proc.returncode, " | ".join((proc.stderr or "").strip().splitlines()[-3:])))
            records = json.loads((tmp / "out.json").read_text())
            if len(records) != len(part):
                raise RuntimeError("{} records for {} ligands".format(len(records), len(part)))
            out.extend(records)
        except Exception as e:
            reason = "mols {}-{}: {}: {}".format(start + 1, start + len(part), type(e).__name__, e)
            out.extend({t: {"error": reason} for t in which} for _ in part)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    import warnings

    warnings.filterwarnings("ignore")
    from rdkit import Chem, RDLogger

    from . import posebusters, posecheck

    RDLogger.DisableLog("rdApp.*")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protein", required=True)
    ap.add_argument("--ligands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", default=",".join(TOOLS))
    ap.add_argument("--strain-timeout", type=float, default=60)
    args = ap.parse_args(argv)
    which = args.which.split(",")
    mols = list(Chem.SDMolSupplier(args.ligands, sanitize=True))
    results = {}
    if "posecheck" in which:
        results["posecheck"] = posecheck.score(args.protein, mols, strain_timeout=args.strain_timeout)
    if "posebusters" in which:
        results["posebusters"] = posebusters.score(args.protein, mols)
    records = [{t: results[t][i] for t in which} for i in range(len(mols))]
    Path(args.out).write_text(json.dumps(records))
    print("pose_worker: {} records -> {}".format(len(records), args.out), file=sys.stderr)


if __name__ == "__main__":
    main()
