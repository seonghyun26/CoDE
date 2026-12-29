"""
Multiprocess featurization: parse each complex ONCE into tensors (coords + type
indices). Frozen 256-d features are derived from these on GPU afterward (pure
function of tensors + frozen net), so we never parse twice.
"""
import os
import sys
import numpy as np
import torch
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _edrscc.featurize import build_data
from _edrscc.common import STRUCT_BASES  # noqa: E402

STRUCT_ROOT = STRUCT_BASES[0]   # dataset/data/pdbbind/structures/pbpp-2020


def _one(pid):
    try:
        d = build_data(pid, STRUCT_ROOT)
        return pid, {
            'lig_coords': d['lig_coords'].numpy().astype(np.float32),
            'pocket_coords': d['pocket_coords'].numpy().astype(np.float32),
            'lig_a_hidx': d['lig_a_hidx'].numpy().astype(np.int64),
            'pocket_a_hidx': d['pocket_a_hidx'].numpy().astype(np.int64),
            'pocket_r_hidx': d['pocket_r_hidx'].numpy().astype(np.int64),
        }, None
    except Exception as e:  # noqa
        return pid, None, str(e)[:150]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--pids_file', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    with open(args.pids_file) as f:
        pids = sorted(set(l.strip() for l in f if l.strip()))

    tensors = {}
    fails = []
    done = 0
    with Pool(args.workers) as pool:
        for pid, t, err in pool.imap_unordered(_one, pids, chunksize=8):
            done += 1
            if t is None:
                fails.append((pid, err))
            else:
                tensors[pid] = t
            if done % 500 == 0:
                print(f'  {done}/{len(pids)}  ok={len(tensors)} fail={len(fails)}', flush=True)

    torch.save({'tensors': tensors, 'failures': fails}, args.out)
    print(f'saved {len(tensors)} tensors; {len(fails)} failures -> {args.out}')
    for pid, err in fails[:20]:
        print('  FAIL', pid, err)


if __name__ == '__main__':
    main()
