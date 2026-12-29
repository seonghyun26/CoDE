#!/usr/bin/env python3
"""Prepare additional CL3 cases with the unchanged Nesso input and ESM protocol."""
from pathlib import Path
import json,os
import pandas as pd
import torch,yaml
import lightning.pytorch as pl
import nesso.main as upstream
from build_inputs import parse_chains,parse_pocket_chains,build_yaml
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'exps/task1/_shared/260921_cl3_extension_cpu'
RUN=OUT/'nesso'

def main():
 torch.set_num_threads(4)
 if torch.cuda.is_available():torch.cuda.set_per_process_memory_fraction(.12,0)
 pl.seed_everything(42,workers=True)
 pids=(OUT/'additional-quality-pids.txt').read_text().split();folder=RUN/'yamls';folder.mkdir(parents=True,exist_ok=True)
 lp=pd.read_csv(ROOT/'dataset/data/pdbbind/raw/LP_PDBBind.csv',index_col=0)
 for pid in pids:
  source=ROOT/'dataset/data/pdbbind/structures/pbpp-2020'/pid
  chains=parse_chains(source/f'{pid}_protein.pdb');assert chains,pid
  if len(chains)>5:
   pocket=parse_pocket_chains(source/f'{pid}_pocket.pdb');selected={k:v for k,v in chains.items() if k in pocket}
   if selected:chains=selected
  (folder/f'{pid}.yaml').write_text(yaml.safe_dump(build_yaml(pid,lp.loc[pid,'smiles'],chains),sort_keys=False))
 assets=ROOT/'model/baselines/Nesso-1';paths=upstream.resolve_paths(RUN/'inference')
 paths.mol_dir.mkdir(parents=True,exist_ok=True);paths.esm_dir.mkdir(parents=True,exist_ok=True)
 source=ROOT/'exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921/inference/processed/esm_embeddings'
 for old in source.glob('*.safetensors'):
  new=paths.esm_dir/old.name
  if not new.exists():new.hardlink_to(old.resolve())
 yamls=sorted(folder.glob('*.yaml'))
 manifest,failed=upstream.preprocess_yamls(yamls,paths.mol_dir,assets/'ccd.pkl',paths.structures_dir,paths.records_dir,num_workers=2)
 manifest.dump(paths.manifest_path)
 (RUN/'preprocessing-failures.json').write_text(json.dumps(failed)+'\n')
 seq,_=upstream.collect_esm_from_yamls(yamls)
 print('Preprocessed',len(manifest.records),'failed',failed,'new ESM sequences',sum(not(paths.esm_dir/f'{k}.safetensors').exists() for k in seq),flush=True)
 upstream.run_esm(seq,paths.esm_dir,upstream.DEFAULT_ESM2_MODEL,assets/'cache/huggingface')
 print('DONE Nesso preparation',len(manifest.records),flush=True)
if __name__=='__main__':main()
