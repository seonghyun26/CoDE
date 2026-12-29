"""
Compute frozen IPNet 256-d features from cached tensors (no re-parse).
For each pid: extract_features (frozen pretrained IPNet) -> pool lig(128) +
pool poc(128) -> concat(256). Saves feats_all.pt = {'feats': {pid: np[256]}}.

Pooling: SUM (default). Diagnostic on lp_edrscc_v2 test (heavy-atom, H stripped):
sum-pool ridge rho ~0.60 vs mean-pool ~0.46 -- IPNet's affinity head was trained
on a SUM readout (interaction count scales with binding), so sum preserves the
signal that mean averages away.
"""
import os
import sys
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graphbap.bapnet import BAPNet

HERE = os.path.dirname(os.path.abspath(__file__))
from _edrscc.common import DATA  # noqa: E402
TENSORS = os.path.join(DATA, 'tensors_all.pt')
CKPT = os.path.join(os.path.dirname(HERE), 'pretrained_models', 'ipnet')
OUT = os.path.join(DATA, 'feats_all.pt')


@torch.no_grad()
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--tensors', default=TENSORS)
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = BAPNet(ckpt_path=CKPT, hidden_nf=128).to(dev)
    net.eval()
    tensors = torch.load(args.tensors)['tensors']

    feats = {}
    oom = []
    for pid, t in tqdm(tensors.items(), desc='feats'):
        try:
            lc = torch.from_numpy(t['lig_coords']).to(dev)
            pc = torch.from_numpy(t['pocket_coords']).to(dev)
            la = torch.from_numpy(t['lig_a_hidx']).to(dev)
            pa = torch.from_numpy(t['pocket_a_hidx']).to(dev)
            pr = torch.from_numpy(t['pocket_r_hidx']).to(dev)
            lm = torch.zeros(lc.shape[0], dtype=torch.long, device=dev)
            pm = torch.zeros(pc.shape[0], dtype=torch.long, device=dev)
            lig_r, poc_r = net.extract_features(lc, pc, la, pa, pr, lm, pm)
            f = torch.cat([lig_r.sum(0), poc_r.sum(0)], dim=0)  # SUM pool
            feats[pid] = f.detach().cpu().numpy().astype(np.float32)
            del lc, pc, la, pa, pr, lm, pm, lig_r, poc_r, f
        except torch.cuda.OutOfMemoryError:
            oom.append(pid)
        finally:
            torch.cuda.empty_cache()   # free between pids — some holdout pockets are large

    torch.save({'feats': feats}, args.out)
    print(f'saved {len(feats)} feats ({len(oom)} OOM-skipped: {oom[:10]}) -> {args.out}')


if __name__ == '__main__':
    main()
