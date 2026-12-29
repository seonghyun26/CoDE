"""05_make_boxes.py — precompute canonical-pose density boxes for fast training.

Why: OTF training reads + resamples a full ccp4 map PER sample PER epoch → GPU starves
(~40% util, data-pipeline bound). This does that resample ONCE, offline, into a small
96³ box per sample. At train time the box loader resamples the 64³ at the augmented pose
from the box (cheap) instead of the full map — same aug semantics, ~85% util expected.

The box is the RAW (un-normalized) density at the CANONICAL pose (R_aug=None), produced by
the EXACT OTF resampler (`_resample_density`, G=96) using the manifest's centroid + Kabsch
(R=I, t=0 for the deposited-frame v2 build). The default is the box the cdgv2 and CoDE_pretrain_v1
corpora read: 116³, so the 64³ crop stays inside at any rotation, stored as uint8 over
[-2.2, 5.0] (box116.dat, ~176 GB for v2's 112,733 positions). The earlier default, 96³
float16 (box96.dat, an 8-voxel margin that covers moderate rotations), is
`--g_box 96 --dtype f16`.

Parallel by pdb_id (each map loaded once), writes disjoint rows of the shared memmap.
An existing box is never overwritten without --force, and --force writes a new file rather
than truncating the old one: box116.dat is hard-linked into several corpus directories.

    python dataset/plinder/05_make_boxes.py --resample_dir <corpus dir> --jobs 100   # full
    python dataset/plinder/05_make_boxes.py --limit 200     # smoke → box116_smoke200.dat
"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, importlib.util, json, time
import fcntl
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[2]
VOX = REPO_ROOT / "voxbind"
DATA = REPO_ROOT / "dataset" / "data"
RESAMPLE_DIR = DATA / "pretrain" / "xray_resample_plinder_v2_perelem"
MANIFEST = RESAMPLE_DIR / "train_manifest.npz"
RECIPE = RESAMPLE_DIR / "resample.json"
G_BOX = 116
OUT_DAT = RESAMPLE_DIR / f"box{G_BOX}.dat"
OUT_META = RESAMPLE_DIR / f"box{G_BOX}_meta.json"
RES = 0.25
DTYPE = np.uint8
QLO, QHI = -2.2, 5.0


def _encode(box):
    """canonical-pose raw density → storage dtype."""
    if DTYPE == np.uint8:
        q = np.clip((box.astype(np.float32) - QLO) / (QHI - QLO), 0.0, 1.0) * 255.0
        return np.rint(q).astype(np.uint8)
    return box.astype(np.float16)


def _load_cd():
    """Load _load_raw_grid + _resample_density from crossdocked_density.py without
    triggering the dataset package's heavy __init__ side effects."""
    p = REPO_ROOT / "dataset" / "crossdocked_density.py"
    spec = importlib.util.spec_from_file_location("cd_box", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


_CD = None; _MM = None; _CCP4 = None; _EXT = None
_CENTROID = None; _R = None; _T = None; _PID = None


def _init(ccp4_dir, ext, n, centroid, Rm, Tm, pid):
    global _CD, _MM, _CCP4, _EXT, _CENTROID, _R, _T, _PID
    _CD = _load_cd()
    _CCP4 = Path(ccp4_dir); _EXT = ext
    _MM = np.memmap(OUT_DAT, dtype=DTYPE, mode="r+", shape=(n, G_BOX, G_BOX, G_BOX))
    _CENTROID, _R, _T, _PID = centroid, Rm, Tm, pid


def _do_pid(args):
    """Resample every sample of one pdb_id (map loaded once) → write boxes to memmap."""
    pid, idxs = args
    path = _CCP4 / f"{pid}{_EXT}"
    grid = _CD._load_raw_grid(path) if path.exists() else None
    if grid is None:
        raise ValueError(f"Missing or unreadable density map: {path}")
    arr, frac_T, nu, nv, nw = grid
    ok = 0
    for i in idxs:
        box = _CD._resample_density(
            arr, frac_T, nu, nv, nw,
            center_cart=_CENTROID[i],
            R_kab=_R[i], t_kab=_T[i],
            R_aug=None, t_aug=None,
            G=G_BOX, res=RES,
        )
        encoded = _encode(box)
        if not np.isfinite(box).all() or not np.isfinite(encoded).all() or encoded.min() == encoded.max():
            raise ValueError(f"Invalid density for {pid} at row {i}")
        _MM[i] = encoded
        ok += 1
    return ok


def main():
    global RESAMPLE_DIR, MANIFEST, RECIPE, OUT_DAT, OUT_META, G_BOX, DTYPE, QLO, QHI
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="first N samples (smoke)")
    ap.add_argument("--dtype", choices=["f16", "i8"], default="i8",
                    help="box storage dtype. f16=float16 (2B/vox); i8=uint8 (1B/vox, half size "
                         "→ 116³ fits 251GB RAM; affine-quantised raw density over [QLO,QHI]).")
    ap.add_argument("--g_box", type=int, default=G_BOX,
                    help="box side (voxels). 116 (default) fully contains the 64^3 crop's "
                         "full-rotation sweep sphere (radius 32*sqrt3=55.4 + interp margin) so NO "
                         "corner zero-fill at any rotation; 96 = moderate rotations (earlier default).")
    ap.add_argument("--resample_dir", default=str(RESAMPLE_DIR),
                    help="dir holding train_manifest.npz + resample.json; box{G}.dat is written here "
                         "(default: the v2 per-element corpus that cdgv2 and CoDE_pretrain_v1 read). "
                         "Pool workers fork after this is set → inherit it.")
    ap.add_argument("--quant_lo", type=float, default=QLO,
                    help="uint8 (i8) affine-quant lower bound on RAW density. Default -2.2 (2Fo-Fc). "
                         "For the mFo-DFc difference map use -2.0 (symmetric, ~std 0.08 → finer bulk).")
    ap.add_argument("--quant_hi", type=float, default=QHI,
                    help="uint8 (i8) affine-quant upper bound on RAW density. Default 5.0 (2Fo-Fc atom "
                         "peaks). For the mFo-DFc difference map use +2.0.")
    ap.add_argument("--force", action="store_true",
                    help="rebuild an existing box. Writes a new file; directories hard-linked to "
                         "the old box keep it.")
    args = ap.parse_args()
    G_BOX = int(args.g_box)
    DTYPE = np.uint8 if args.dtype == "i8" else np.float16
    QLO, QHI = float(args.quant_lo), float(args.quant_hi)
    RESAMPLE_DIR = Path(args.resample_dir)
    MANIFEST = RESAMPLE_DIR / "train_manifest.npz"
    RECIPE = RESAMPLE_DIR / "resample.json"
    tag = f"_smoke{args.limit}" if args.limit else ""
    OUT_DAT = RESAMPLE_DIR / f"box{G_BOX}{tag}.dat"
    OUT_META = RESAMPLE_DIR / f"box{G_BOX}{tag}_meta.json"
    final = OUT_DAT
    with (RESAMPLE_DIR / f".{final.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists() and not args.force:
            if final.stat().st_size and OUT_META.exists() and OUT_META.stat().st_size:
                raise SystemExit(f"[refuse] {final} exists. Pass --force to rebuild it.")
            if final.stat().st_nlink > 1:
                raise SystemExit(f"Refusing to replace shared box without metadata: {final}")
        OUT_DAT = final.with_suffix(".dat.partial")
        pending_meta = OUT_META.with_suffix(".json.partial")
        OUT_DAT.unlink(missing_ok=True)
        try:
            done = build(args, pending_meta)
            OUT_META.unlink(missing_ok=True)
            OUT_DAT.replace(final)
            pending_meta.replace(OUT_META)
            print(f"[done] {done:,} boxes → {final}")
        finally:
            OUT_DAT.unlink(missing_ok=True)
            pending_meta.unlink(missing_ok=True)


def box_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(args, pending_meta):
    man = np.load(MANIFEST, allow_pickle=True)
    pid = np.asarray(man["pdb_id"]).astype(str)
    centroid = np.asarray(man["centroid"], dtype=np.float32)
    Rm = np.asarray(man["R"], dtype=np.float32)
    Tm = np.asarray(man["t"], dtype=np.float32)
    ok_mask = np.asarray(man["ok"], dtype=bool)
    n = len(pid)
    recipe = json.loads(RECIPE.read_text())
    ccp4_dir = recipe["ccp4_dir"]; ext = recipe.get("ccp4_ext", ".ccp4")

    _bpv = np.dtype(DTYPE).itemsize
    sel = np.arange(args.limit if args.limit else n)
    print(f"[05_make_boxes] N={n:,}  building {len(sel):,}  G_box={G_BOX}  res={RES}  dtype={np.dtype(DTYPE).name}")
    print(f"  ccp4: {ccp4_dir}  →  {OUT_DAT}  (~{n*G_BOX**3*_bpv/1e9:.0f} GB)"
          + (f"  quant [{QLO},{QHI}]" if DTYPE == np.uint8 else ""))

    mm = np.memmap(OUT_DAT, dtype=DTYPE, mode="w+", shape=(n, G_BOX, G_BOX, G_BOX))
    del mm

    groups = defaultdict(list)
    for i in sel:
        if ok_mask[i]:
            groups[pid[i]].append(int(i))
    tasks = list(groups.items())
    print(f"  {len(tasks):,} unique pids over {sum(len(v) for _, v in tasks):,} samples")

    t0 = time.time(); done = 0
    with mp.Pool(args.jobs, initializer=_init,
                 initargs=(ccp4_dir, ext, n, centroid, Rm, Tm, pid)) as pool:
        for k, nok in enumerate(pool.imap_unordered(_do_pid, tasks, chunksize=4)):
            done += nok
            if (k + 1) % 500 == 0 or (k + 1) == len(tasks):
                el = time.time() - t0
                rate = done / max(el, 1e-9)
                print(f"  pids {k+1:,}/{len(tasks):,}  boxes {done:,}  "
                      f"{rate:.0f}/s  eta {(len(sel)-done)/max(rate,1e-9)/60:.0f}m", flush=True)

    if not done or done != int(ok_mask[sel].sum()):
        raise RuntimeError(f"Expected {ok_mask[sel].sum()} density boxes, wrote {done}")
    pending_meta.write_text(json.dumps(dict(
        validated_rows=done, sha256=box_digest(OUT_DAT),
        n=int(n), g_box=G_BOX, res=RES, dtype=np.dtype(DTYPE).name,
        quant_lo=(QLO if DTYPE == np.uint8 else None),
        quant_hi=(QHI if DTYPE == np.uint8 else None),
        raw=True, norm_recipe=recipe.get("normalization"),
        note="canonical-pose RAW density boxes; train-time resamples 64^3 at aug pose then "
             "applies recipe norm + derives gradmag (mirrors DatasetCrossDockedDensity).",
    ), indent=2))
    return done


if __name__ == "__main__":
    main()
