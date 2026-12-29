#!/usr/bin/env python3
"""Nesso official inference with fixed pooled Pairformer features.

Run with normal ``nesso predict`` arguments (including --save_metadata).
Only the output writer changes; weights, inputs, and model forward are unchanged.
The representation is fixed before decoding: concat(mean(z_pp), mean(z_pl),
mean(z_ll)), following the blocks in upstream tutorial/extract_features.py.
Set NESSO_SAVE_FULL=1 to retain full official tensors for extraction verification.
NESSO_GPU_MEMORY_FRACTION caps this process's allocator on a shared GPU.
"""
from pathlib import Path
import json
import os
import time
import numpy as np
import torch
import nesso.main as upstream
from nesso.data import const
from nesso.data.writer import NessoWriter


def pool_pairformer(z, mol_type):
    z = z.detach().float().cpu()
    mol_type = mol_type.detach().cpu()
    p = (mol_type == const.chain_type_ids['PROTEIN']).nonzero(as_tuple=True)[0]
    l = (mol_type == const.chain_type_ids['NONPOLYMER']).nonzero(as_tuple=True)[0]
    if not len(p) or not len(l):
        raise ValueError('Both protein and ligand tokens are required')
    blocks = [z[p][:,p], z[p][:,l], z[l][:,l]]
    vector = torch.cat([b.mean((0,1)) for b in blocks]).numpy()
    if not np.isfinite(vector).all():
        raise ValueError('Non-finite pooled Pairformer features')
    return vector, {'n_protein_tokens':len(p),'n_ligand_tokens':len(l),
                    'pair_dim':int(z.shape[-1]),'dim':len(vector)}


class PooledWriter(NessoWriter):
    def __init__(self, *args, **kwargs):
        if not kwargs.get('save_metadata'):
            raise ValueError('Pass --save_metadata to expose the Pairformer tensors')
        super().__init__(*args, **kwargs)
        self.save_metadata = os.environ.get('NESSO_SAVE_FULL') == '1'
        self.last = time.monotonic()

    def write_on_batch_end(self, trainer, pl_module, prediction, batch_indices,
                           batch, batch_idx, dataloader_idx):
        if prediction.get('exception') is not True:
            vector, metadata = pool_pairformer(prediction['z_full'], prediction['mol_type_refined'])
            rid = str(prediction['record_id'])
            folder = self.output_dir / rid
            folder.mkdir(parents=True, exist_ok=True)
            temp = folder / 'representation.tmp.npy'
            np.save(temp, vector)
            temp.replace(folder / 'representation.npy')
            metadata.update(record_id=rid, pooling='concat(mean(z_pp),mean(z_pl),mean(z_ll))',
                            seconds_since_previous=time.monotonic()-self.last)
            (folder/'representation.json').write_text(json.dumps(metadata,indent=2)+'\n')
            print('POOLED '+json.dumps(metadata),flush=True)
            self.last = time.monotonic()
        super().write_on_batch_end(trainer, pl_module, prediction, batch_indices,
                                  batch, batch_idx, dataloader_idx)


def main():
    frac = os.environ.get('NESSO_GPU_MEMORY_FRACTION')
    if frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(frac),0)
    upstream.NessoWriter = PooledWriter
    upstream.cli()


if __name__ == '__main__':
    main()
