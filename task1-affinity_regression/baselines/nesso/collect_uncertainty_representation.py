#!/usr/bin/env python3
"""Validate/collect Nesso CL3 features; refuse silently incomplete cohorts."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    args = ap.parse_args()
    run = args.run_dir.resolve()
    split = pd.read_csv(ROOT/'voxbind/splits/lp_edrscc_v2_cl123.csv')
    ids = split.loc[split['split'].eq('test'),'pid'].str.lower().tolist()
    assert len(ids) == len(set(ids)) == 733
    pred_dir = run/'inference/predictions'
    missing = [pid for pid in ids if not (pred_dir/pid/'representation.npy').exists()
               or not (pred_dir/pid/'affinity.json').exists()]
    if missing:
        raise RuntimeError(f'Missing {len(missing)}/733 predictions: {missing}')
    matrix = np.stack([np.load(pred_dir/pid/'representation.npy',allow_pickle=False) for pid in ids])
    assert matrix.shape == (733,384) and np.isfinite(matrix).all()
    lp = pd.read_csv(ROOT/'dataset/data/pdbbind/raw/LP_PDBBind.csv',index_col=0)
    lp.index = lp.index.str.lower()
    rows=[]
    for pid in ids:
        s=json.loads((pred_dir/pid/'affinity.json').read_text())
        r=json.loads((pred_dir/pid/'representation.json').read_text())
        rows.append({'pid':pid,'y_true':float(lp.loc[pid,'value']),
                     'y_pred':6-float(s['affinity_pred_value']),**s,
                     'n_protein_tokens':r['n_protein_tokens'],
                     'n_ligand_tokens':r['n_ligand_tokens']})
    predictions=pd.DataFrame(rows)
    assert np.isfinite(predictions.select_dtypes('number').to_numpy()).all()
    np.savez_compressed(run/'test-representations.npz',pids=np.array(ids),features=matrix)
    predictions.to_csv(run/'predictions.csv',index=False)
    y=predictions.y_true.to_numpy();p=predictions.y_pred.to_numpy()
    metrics={'n':len(y),'pearson':float(pearsonr(y,p).statistic),
             'spearman':float(spearmanr(y,p).statistic),
             'rmse':float(np.sqrt(np.mean((y-p)**2))),'mae':float(np.mean(np.abs(y-p))),
             'scope':'affinity-pretraining overlap: additional reference, not leakage-free evaluation'}
    (run/'affinity-metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    metadata=json.loads((run/'run.json').read_text())
    metadata.update(status='complete',n=733,
                    completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    features=str(run/'test-representations.npz'),
                    feature_sha256=sha(run/'test-representations.npz'),
                    split_sha256=sha(ROOT/'voxbind/splits/lp_edrscc_v2_cl123.csv'),
                    input_pid_order_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                    affinity_metrics=metrics,
                    collector_sha256=sha(Path(__file__)))
    (run/'run.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    main()
