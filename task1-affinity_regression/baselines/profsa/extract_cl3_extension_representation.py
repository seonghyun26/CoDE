#!/usr/bin/env python3
"""CPU ProFSA embeddings with the uploaded frozen weights and original data pipeline."""
import os
from pathlib import Path
import argparse,hashlib,importlib.util,json,shutil,sys,time
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[3]
ASSETS=ROOT/'model_zoo/baselines/ProFSA';SOURCE=Path(__file__).resolve().parent
sys.path.insert(0,str(SOURCE))
from src.dataset.profsa import ProFSADataset
from src.model.drugclip import DrugCLIPReg
OUT=ROOT/'exps/task1/_shared/260921_cl3_extension_cpu'

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');parser.add_argument('--unicore-source',default=os.environ.get('UNICORE_SOURCE'),help='UniCore source checkout (default: $UNICORE_SOURCE); used only to record the commit');args=parser.parse_args()
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 torch.set_float32_matmul_precision('highest')
 if args.device=='cuda':torch.cuda.set_per_process_memory_fraction(.06,0)
 folder=OUT/'profsa';folder.mkdir(exist_ok=True)
 original=torch.load(ASSETS/'representation/repr_lp_edrscc_v2_test_seed0.pt',map_location='cpu',weights_only=False)['features']
 extra=(OUT/'additional-quality-pids.txt').read_text().split();target=pd.read_csv(OUT/'extended-per-complex.csv').pid.tolist()
 smoke=[p for p in sorted(original) if p in set(target)][:5]
 pids=smoke+[p for p in target if p not in smoke]
 spec=importlib.util.spec_from_file_location('profsa_lmdb_source',SOURCE/'_edrscc/src/make_lmdb.py');source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
 source.STRUCT_BASES=[str(ROOT/'dataset/data/pdbbind/structures/pbpp-2020')]
 lp=pd.read_csv(ROOT/'dataset/data/pdbbind/raw/LP_PDBBind.csv',index_col=0)
 entries=[]
 for pid in pids:
  row,status=source.build_entry(pid,lp.loc[pid,'value']);assert status=='ok',(pid,status);entries.append(row)
 source.write_lmdb(entries,str(folder/'extension.lmdb'))
 for name in ['dict_mol.txt','dict_pkt.txt']:shutil.copyfile(SOURCE/'src/dataset/components/unimol/dictionary'/name,folder/name)
 cfg=OmegaConf.load(ASSETS/'cfg/probe_run_resolved_config.yaml').model.cfg
 cfg.data_dir=str(folder);cfg.pretrained_weights=str(ASSETS/'checkpoint/last.ckpt')
 model=DrugCLIPReg(cfg).eval().to(args.device)
 dataset=ProFSADataset(data_dir=str(folder),data_file='extension.lmdb',mol_dict_file='dict_mol.txt',pocket_dict_file='dict_pkt.txt',max_pocket_atoms=256,max_seq_len=512,shuffle=False,seed=0,ligand_atoms_key='atoms',ligand_coord_key='coordinates',pocket_atoms_key='pocket_atoms',pocket_coord_key='pocket_coordinates',affinity_key='label')
 loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0,collate_fn=dataset.dataset.collater)
 vectors={};start=time.time();checks=[]
 with torch.no_grad():
  for i,batch in enumerate(loader):
   data={k:v.to(args.device) if isinstance(v,torch.Tensor) else v for k,v in batch['net_input'].items()}
   vector=torch.cat((model.forward_mol(**data,return_rep=True,normalize_rep=False),model.forward_pocket(**data,return_rep=True,normalize_rep=False)),dim=1)[0].cpu().numpy()
   pid=str(batch['pocket_name'][0]).lower();assert pid in set(pids) and pid not in vectors
   assert vector.shape==(1024,) and np.isfinite(vector).all()
   vectors[pid]=vector
   if pid in smoke:
    ref=np.asarray(original[pid]);diff=np.abs(vector-ref);relative=np.linalg.norm(vector-ref)/np.linalg.norm(ref)
    checks.append(dict(pid=pid,max_abs=float(diff.max()),relative_l2=float(relative)))
    print('ProFSA smoke',checks[-1],flush=True)
    # CPU fallback kernels need not match archived fused-GPU arithmetic bitwise.
    # Re-extract the entire cohort in this environment rather than mixing caches.
    assert relative<.02,checks[-1]
   if (i+1)%20==0 or i+1==len(pids):
    ids=sorted(vectors);np.savez_compressed(folder/'partial-features.npz',pids=np.asarray(ids),features=np.stack([vectors[p] for p in ids]));print('ProFSA',i+1,'/',len(pids),'seconds',round(time.time()-start,1),flush=True)
 full=vectors
 np.savez_compressed(OUT/'ProFSA-features.npz',pids=np.asarray(target),features=np.stack([full[p] for p in target]))
 shallow=Path(args.unicore_source)/'.git/shallow' if args.unicore_source else None
 unicore_commit=shallow.read_text().strip() if shallow is not None and shallow.is_file() else None
 meta=dict(n=len(target),added=len(extra),smoke=checks,checkpoint_sha256=hashlib.sha256((ASSETS/'checkpoint/last.ckpt').read_bytes()).hexdigest(),source='uploaded ProFSA code, official UniCore ordinary PyTorch kernels; all 1163 cases re-extracted in the same environment',unicore_commit=unicore_commit,feature_layer='unnormalized ligand CLS + pocket CLS, 512+512',preprocessing='uploaded make_lmdb + ProFSADataset; seed0; 256-atom distance-biased random pocket crop, single ligand crystal conformer',device=args.device,precision='float32; TF32 disabled')
 (OUT/'ProFSA-features.json').write_text(json.dumps(meta,indent=2)+'\n');print('DONE ProFSA',len(target),flush=True)
if __name__=='__main__':main()
