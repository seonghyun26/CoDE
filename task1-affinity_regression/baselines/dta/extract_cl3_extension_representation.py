#!/usr/bin/env python3
"""Apply the existing validation-selected DeepDTA CPU checkpoint to extra CL3 cases."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import torch
from DeepPurpose import DTI
from DeepPurpose.utils import data_process,data_process_loader
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'exps/task1/_shared/260921_cl3_extension_cpu'
BASE=ROOT/'exps/task1/DeepDTA/cpu-refit-cl123-seed0-20260921'

def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 extra=(OUT/'additional-quality-pids.txt').read_text().split()
 old=np.load(BASE/'test-representations.npz');old_features=dict(zip(old['pids'].tolist(),old['features']))
 pids=list(old_features)[:2]+extra
 checkpoint=torch.load(BASE/'best-checkpoint.pt',map_location='cpu',weights_only=False)
 model=DTI.model_initialize(**checkpoint['config']);network=model.model
 network.load_state_dict(checkpoint['model_state_dict']);network.eval()
 lp=pd.read_csv(ROOT/'dataset/data/pdbbind/raw/LP_PDBBind.csv').rename(columns={'Unnamed: 0':'pid'}).set_index('pid').loc[pids]
 data=data_process(lp.smiles.to_numpy(),lp.seq.to_numpy(),lp.value.to_numpy(),'CNN','CNN',split_method='no_split',random_seed=0)
 assert np.array_equal(data.SMILES,lp.smiles)
 loader=DataLoader(data_process_loader(data.index.values,data.Label.values,data,**checkpoint['config']),batch_size=64,shuffle=False,num_workers=0)
 vectors=[]
 with torch.no_grad():
  for i,(drug,protein,_) in enumerate(loader):
   vectors.append(torch.cat((network.model_drug(drug.float()),network.model_protein(protein.float())),1).numpy())
   print('DeepDTA batches',i+1,'/',len(loader),flush=True)
 values=np.concatenate(vectors);assert values.shape==(len(pids),512) and np.isfinite(values).all()
 difference=max(float(np.abs(values[i]-old_features[pid]).max()) for i,pid in enumerate(pids[:2]));assert difference<1e-4,difference
 features={**old_features,**dict(zip(extra,values[2:]))};ids=sorted(features)
 np.savez_compressed(OUT/'DeepDTA-features.npz',pids=np.asarray(ids),features=np.stack([features[p] for p in ids]))
 meta=dict(n=len(ids),added=len(extra),feature_dim=512,checkpoint=str(BASE/'best-checkpoint.pt'),checkpoint_sha256=hashlib.sha256((BASE/'best-checkpoint.pt').read_bytes()).hexdigest(),original_feature_max_abs_difference=difference,operation='inference only; original CNN concat, no model refitting')
 (OUT/'DeepDTA-features.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True)
if __name__=='__main__':main()
