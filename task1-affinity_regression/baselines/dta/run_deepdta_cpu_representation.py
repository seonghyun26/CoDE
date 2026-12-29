#!/usr/bin/env python3
"""Refit the repository's DeepPurpose CNN/CNN baseline on CPU and save real embeddings.

Run with a DeepPurpose 0.1.5 environment; see README_cpu_representation.md.
The historical manuscript predictions are never replaced. Test labels are evaluated
only after selecting the minimum-validation-MSE checkpoint over the full 100 epochs.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import argparse, hashlib, importlib.metadata, json, random, sys, time
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from DeepPurpose import DTI
from DeepPurpose.utils import data_process, generate_config, data_process_loader
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
SPLIT = ROOT/'voxbind/splits/lp_edrscc_v2_cl123.csv'
LP = ROOT/'dataset/data/pdbbind/raw/LP_PDBBind.csv'
DEFAULT_OUT = ROOT/'exps/task1/DeepDTA/cpu-refit-cl123-seed0-20260921'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str)+'\n')
    tmp.replace(path)

def metrics(y, p):
    return dict(n=len(y), pearson=float(pearsonr(y,p).statistic),
                spearman=float(spearmanr(y,p).statistic),
                rmse=float(np.sqrt(np.mean((y-p)**2))), mae=float(np.mean(abs(y-p))))

def prepare(out, seed):
    split = pd.read_csv(SPLIT); split.pid = split.pid.str.lower()
    assert split.pid.is_unique and set(split.split)=={'train','val','test'}
    source = pd.read_csv(LP).rename(columns={'Unnamed: 0':'pid'})
    source.pid = source.pid.str.lower(); assert source.pid.is_unique
    joined = split.merge(source[['pid','seq','smiles','value']], on='pid',
                         validate='one_to_one', how='left').rename(columns={'value':'pK'})
    assert joined[['seq','smiles','pK']].notna().all().all()
    assert joined.seq.map(lambda x:isinstance(x,str) and len(x)>0).all()
    assert joined.smiles.map(lambda x:isinstance(x,str) and len(x)>0).all()
    data = {}; (out/'data').mkdir(parents=True, exist_ok=True)
    for part, expected in [('train',1559),('val',410),('test',733)]:
        rows = joined[joined.split==part].reset_index(drop=True)
        assert len(rows)==expected
        rows.to_csv(out/'data'/f'{part}.csv',index=False)
        processed = data_process(rows.smiles.to_numpy(), rows.seq.to_numpy(),
                                 rows.pK.to_numpy(), 'CNN', 'CNN',
                                 split_method='no_split', random_seed=seed)
        # DeepPurpose's no_split preserves order. Explicitly verify PID alignment.
        assert np.array_equal(processed.Label.to_numpy(), rows.pK.to_numpy())
        assert np.array_equal(processed.SMILES.to_numpy(), rows.smiles.to_numpy())
        assert np.array_equal(processed['Target Sequence'].to_numpy(), rows.seq.to_numpy())
        data[part] = rows, processed
    expected = pd.read_csv(ROOT/'figures/fig-uncertainty/affinity/cl3-5seed/per-complex.csv').set_index('pid')
    test = data['test'][0].set_index('pid')
    assert set(test.index)==set(expected.index)
    assert np.allclose(test.loc[expected.index,'pK'],expected.y_true,atol=1e-6)
    return data

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--epochs',type=int,default=100)
    ap.add_argument('--out',type=Path,default=DEFAULT_OUT)
    a=ap.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'run.json').exists():
        raise SystemExit(f'Run already exists: {out}; choose a fresh --out directory.')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    # DeepPurpose imports reset RNGs; seed AFTER imports so the requested seed is real.
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    assert not torch.cuda.is_available()
    data=prepare(out,a.seed)
    config=generate_config(drug_encoding='CNN',target_encoding='CNN',
                           cls_hidden_dims=[1024,512],train_epoch=a.epochs,
                           LR=1e-3,batch_size=256,result_folder=str(out/'training'))
    model=DTI.model_initialize(**config)
    provenance=dict(status='training',seed=a.seed,threads=a.threads,device='cpu',
                    epochs=a.epochs,selection='minimum validation MSE over all epochs',
                    config=config,split_sha256=sha(SPLIT),input_sha256=sha(LP),
                    script_sha256=sha(__file__),torch_version=torch.__version__,
                    deeppurpose_version=importlib.metadata.version('DeepPurpose'),
                    deeppurpose_dti_sha256=sha(DTI.__file__),
                    split_counts={k:len(v[0]) for k,v in data.items()},
                    caveat='CPU refit; original manuscript checkpoint/package version unavailable. Seed set after DeepPurpose import, which otherwise resets RNGs.',
                    representation='concatenated drug and protein CNN embeddings immediately before affinity MLP; 256 + 256 dimensions',
                    source='https://github.com/kexinhuang12345/DeepPurpose',
                    original_recipe='task1-affinity_regression/baselines/dta/run_deeppurpose.py',
                    command=sys.argv)
    atomic_json(out/'run.json',provenance)
    history=[];best={'mse':float('inf'),'epoch':None};start=time.perf_counter()
    original_test=model.test_
    def record_validation(loader, network, *args, **kwargs):
        values=original_test(loader,network,*args,**kwargs)
        epoch=len(history)+1;mse=float(values[0]);elapsed=time.perf_counter()-start
        history.append(dict(epoch=epoch,val_mse=mse,val_pearson=float(values[1]),elapsed_seconds=elapsed))
        pd.DataFrame(history).to_csv(out/'learning-curve.csv',index=False)
        if mse<best['mse']:
            best.update(mse=mse,epoch=epoch)
            tmp=out/'best-checkpoint.pt.tmp'
            torch.save(dict(model_state_dict=network.state_dict(),config=config,epoch=epoch,val_mse=mse,seed=a.seed),tmp)
            tmp.replace(out/'best-checkpoint.pt')
        atomic_json(out/'progress.json',dict(epoch=epoch,total_epochs=a.epochs,best=best,elapsed_seconds=elapsed))
        print(f'CPU epoch {epoch}/{a.epochs} val_mse={mse:.5f} best_epoch={best["epoch"]} elapsed={elapsed:.1f}s',flush=True)
        return values
    model.test_=record_validation
    # No test dataset or test labels are passed into the training routine.
    # Keep DeepPurpose's TensorBoard runs inside this experiment's folder.
    previous_cwd=Path.cwd();os.chdir(out)
    try:
        model.train(data['train'][1],data['val'][1],verbose=False)
    finally:
        os.chdir(previous_cwd)
    model.test_=original_test
    checkpoint=torch.load(out/'best-checkpoint.pt',map_location='cpu',weights_only=False)
    for k,v in model.model.state_dict().items():
        assert torch.equal(v.cpu(),checkpoint['model_state_dict'][k].cpu()),k
    model.save_model(str(out/'model'))
    network=model.model.eval()
    feature_blocks={};reports={}
    for part,(rows,processed) in data.items():
        loader=DataLoader(data_process_loader(processed.index.values,processed.Label.values,processed,**config),
                          batch_size=128,shuffle=False,num_workers=0)
        pred=[];features=[]
        with torch.no_grad():
            for drug,protein,_ in loader:
                z=torch.cat((network.model_drug(drug.float()),network.model_protein(protein.float())),dim=1)
                q=z
                for i,layer in enumerate(network.predictor):
                    q=layer(q) if i==len(network.predictor)-1 else torch.relu(network.dropout(layer(q)))
                assert torch.allclose(q,network(drug.float(),protein.float()),atol=1e-6)
                pred.append(q[:,0].cpu().numpy());features.append(z.cpu().numpy())
        pred=np.concatenate(pred);features=np.concatenate(features)
        assert features.shape==(len(rows),512) and np.isfinite(features).all()
        pids=rows.pid.to_numpy(dtype=str)
        np.savez_compressed(out/f'{part}-representations.npz',pids=pids,features=features)
        pd.DataFrame(dict(pid=pids,y_true=rows.pK,y_pred=pred)).to_csv(out/f'{part}-predictions.csv',index=False)
        reports[part]=metrics(rows.pK.to_numpy(),pred)
    provenance.update(status='complete',best_epoch=best['epoch'],best_val_mse=best['mse'],
                      elapsed_seconds=time.perf_counter()-start,metrics=reports,
                      checkpoint_sha256=sha(out/'best-checkpoint.pt'),
                      test_features_sha256=sha(out/'test-representations.npz'))
    atomic_json(out/'run.json',provenance)
    print(json.dumps(reports,indent=2),flush=True)

if __name__=='__main__':main()
