#!/usr/bin/env python3
"""Shard official Nesso inference over already prepared CL3 inputs.

No YAML/conformer/ESM regeneration: all shards read one prepared manifest.
Use --shard 0..3 --shards 4 with a different CUDA_VISIBLE_DEVICES per worker.
"""
from pathlib import Path
import argparse
from dataclasses import replace
import json
import os
import time
import torch
import lightning.pytorch as pl
from nesso.data.types import Manifest
from nesso.data.inference import NessoInferenceDataModule
from nesso.model.models.nesso1 import Nesso1
from extract_uncertainty_representation import PooledWriter

ROOT = Path(__file__).resolve().parents[3]


def complete(folder):
    if not (folder/'representation.npy').exists():
        return False
    try:
        stats=json.loads((folder/'affinity.json').read_text())
        return 'affinity_pred_value' in stats
    except (FileNotFoundError,json.JSONDecodeError):
        return False


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--shard',type=int,required=True)
    ap.add_argument('--shards',type=int,default=4)
    ap.add_argument('--expected-count',type=int,default=733)
    ap.add_argument('--accelerator',choices=['cpu','gpu'],default='gpu')
    args=ap.parse_args()
    assert 0<=args.shard<args.shards
    run=args.run_dir.resolve();processed=run/'inference/processed'
    manifest=Manifest.load(processed/'manifest.json')
    records=sorted(manifest.records,key=lambda r:r.id)
    expected={p.stem for p in (run/'yamls').glob('*.yaml')}
    assert len(expected)==args.expected_count and len({r.id for r in records})==len(records)
    assert {r.id for r in records}<=expected
    print('Preprocessing omissions (must be repaired before collection):',sorted(expected-{r.id for r in records}),flush=True)
    assigned=records[args.shard::args.shards]
    pending=[r for r in assigned if not complete(run/'inference/predictions'/r.id)]
    print(f'Shard {args.shard}/{args.shards}: {len(pending)} pending / {len(assigned)} assigned',flush=True)
    if not pending:return
    pl.seed_everything(42,workers=True)
    if args.accelerator=='gpu':
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('NESSO_GPU_MEMORY_FRACTION','0.16')),0)
    torch.set_grad_enabled(False)
    assets=ROOT/'model/baselines/Nesso-1'
    model=Nesso1.from_pretrained(assets/'v1.0.0')
    model.use_kernels=False
    model.predict_args.update({'pose_protein_cutoff':15.0,'recycling_steps':5,
        'affinity_protein_cutoff':15.0,'refine_protein_inference':True,
        'refine_protein_cutoff':22.0,'refine_protein_tokens_budget':256,'save_metadata':True})
    model.eval()
    data=NessoInferenceDataModule(manifest=replace(manifest,records=pending),
        target_dir=processed,esm_emb_dir=processed/'esm_embeddings',
        ligand_dir=processed/'rdkit_conformers',ccd_pkl=assets/'ccd.pkl',
        num_workers=2,use_esm_all_layers=False,esm_emb_dim=1280,esm_num_layers=33)
    writer=PooledWriter(output_dir=run/'inference/predictions',save_metadata=True)
    trainer=pl.Trainer(accelerator=args.accelerator,devices=1,
        precision='bf16-mixed' if args.accelerator=='gpu' else '32',logger=False,
        enable_checkpointing=False,enable_progress_bar=False,callbacks=[writer])
    start=time.monotonic()
    trainer.predict(model,datamodule=data,return_predictions=False)
    missing=[r.id for r in assigned if not complete(run/'inference/predictions'/r.id)]
    status={'shard':args.shard,'shards':args.shards,'n_assigned':len(assigned),
            'n_pending_at_start':len(pending),'missing':missing,'failed':writer.failed,
            'elapsed_seconds':time.monotonic()-start,'status':'complete' if not missing else 'incomplete'}
    (run/f'shard-{args.shard}-status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status),flush=True)
    if missing:raise RuntimeError(f'Missing {len(missing)} cases in shard {args.shard}: {missing}')


if __name__=='__main__':main()
