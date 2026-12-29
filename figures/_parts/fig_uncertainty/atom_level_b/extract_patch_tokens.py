"""Per-spatial-patch tokens (512 x 640) from frozen CoE / CoDE, CPU.

Tokens are (group, patch); per-patch vector = mean over groups (== DensityViT._pool_groups),
so mean over the 512 patches must reproduce the cached pooled feature (checked per pid).
Run with cwd = exps/task1/_shared/260923_atom_level_b; writes <arm>_patch_tokens.pt and <arm>_pool_check.csv there.
"""
import sys, time, argparse, importlib.util
from pathlib import Path
import gemmi  # noqa: F401 - load the Conda C++ runtime before PyTorch
import numpy as np, pandas as pd, torch
from omegaconf import OmegaConf
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m


sys.path.insert(0, str(ROOT / "task1-affinity_regression"))  # its src/ package
from src.encoder import encode_tokens, load_encoder  # noqa: E402
from voxbind.models.mae_ops import gradient_magnitude3d, per_sample_zscore  # noqa: E402
pp = module('p01b', ROOT/'dataset/pdbbind/01b_pdbbind_preprocess.py')
from voxbind.voxelizer import Voxelizer

ARMS = {
    'CoE': dict(exp='coords_100m_v2_mask075', epoch=49, density=False,
                cache='dataset/data/pdbbind/features/atomblob_e49_v5_260723_ar_cvit_100m_v2_mask075_coords.pt'),
    'CoDE': dict(exp='CDG_v2', epoch=25, density=True,
                 cache='dataset/data/pdbbind/features/atomblob_density_gradmag_e25_v5_260806_cdg_100m_v2_ep100_e25.pt'),
}
STRUCT = ROOT/'dataset/data/pdbbind/structures/pbpp-2020'
DENS = ROOT/'dataset/data/pdbbind/voxels_v5/density'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('arm'); ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--threads', type=int, default=14); a = ap.parse_args()
    torch.set_num_threads(a.threads); spec = ARMS[a.arm]
    exp = ROOT/'model'/spec['exp']; enc = load_encoder(exp, spec['epoch'], 'cpu', cfg=OmegaConf.load(exp/'cfg.yaml'))
    vox = Voxelizer(grid_dim=64, resolution=.25, radius=.5, cubes_around=8, device='cpu', backend='pyuul')
    cache = torch.load(ROOT/spec['cache'], map_location='cpu', weights_only=False)['features']
    pids = pd.read_csv(ROOT/'figures/fig-uncertainty/representation/oof-predictions.csv').pid.tolist()
    if a.max: pids = pids[:a.max]
    out, checks, t = {}, [], time.time()
    with torch.inference_mode():
        for i, pid in enumerate(pids):
            b = STRUCT/pid
            lx, lc, center, _, _ = pp.parse_ligand_sdf(b/f'{pid}_ligand.sdf')
            px, pc, _ = pp.parse_pocket_pdb(b/f'{pid}_pocket.pdb')
            v, _ = pp.voxelize_complex(lx, lc, px, pc, vox, 'cpu', ligand_vdw=True, ligand_center=center)
            x = torch.from_numpy(v.astype(np.float16).astype(np.float32))
            if spec['density']:
                d = torch.from_numpy(np.load(DENS/f'{pid}.npy').astype(np.float32)).unsqueeze(0)
                g = per_sample_zscore(gradient_magnitude3d(d.unsqueeze(0))).squeeze(0)
                x = torch.cat([x, d, g], 0)
            tok = encode_tokens(enc, x[None])[0]                        # (nG*512, 640)
            patch = tok.reshape(-1, 512, tok.shape[-1]).mean(0)             # (512, 640)
            ref = cache[pid].float()
            pooled = patch.mean(0)
            checks.append(dict(pid=pid, cos=float(torch.nn.functional.cosine_similarity(pooled, ref, 0)),
                               rel_err=float((pooled - ref).norm() / ref.norm())))
            out[pid] = dict(patch=patch.half().numpy(), center=np.asarray(center, np.float32))
            if (i + 1) % 25 == 0 or i + 1 == len(pids):
                c = pd.DataFrame(checks)
                print(f'{a.arm} {i+1}/{len(pids)} {time.time()-t:.0f}s  cos min {c.cos.min():.5f} med {c.cos.median():.6f}', flush=True)
    torch.save(out, f'{a.arm}_patch_tokens.pt'); pd.DataFrame(checks).to_csv(f'{a.arm}_pool_check.csv', index=False)


if __name__ == '__main__':
    main()
