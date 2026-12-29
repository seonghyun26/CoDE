#!/usr/bin/env python3
"""Nested-ridge decoding of the 5 Å contact B factor (b_interface5) and its protein-normalized form (b_interface5_z)
for the five motivation-figure models, on the same 732 complete CL3 cases and outer folds as every other descriptor.

decode() selects alpha and scales each target separately, so decoding only these two targets is the same fit as adding
them to the original eight-target call. That is checked, not assumed: each model's stored b_contact_invd2 / _z OOF
predictions are reproduced first from the same features. Writes representation/interface5/."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .affinity_density import decode
from .decode_baseline import load_features
from .paths import REPRESENTATION, METRIC_REVIEW

VALUES = METRIC_REVIEW / 'ranking-by-metric-filtered-cl3' / 'interface-b-factor-5A.csv'
OUT = REPRESENTATION / 'interface5'
OLD = ['b_contact_invd2', 'b_contact_invd2_z']
NEW = ['b_interface5', 'b_interface5_z']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    """{arm: (features path, stored OOF csv)} exactly as recorded by each model's decoder."""
    out = {}
    for arm in ['CoE', 'CoDE']:
        meta = json.loads((REPRESENTATION / f'{arm}-decoder.json').read_text())['feature_protocol']
        assert sha(meta['features']) == meta['sha256'], arm
        out[arm] = (Path(meta['features']), REPRESENTATION / 'oof-predictions.csv')
    for arm in ['DeepDTA', 'ProFSA', 'Nesso-1']:
        meta = json.loads((REPRESENTATION / 'baselines' / arm / 'decoder.json').read_text())
        assert sha(meta['features']) == meta['feature_sha256'], arm
        out[arm] = (Path(meta['features']), REPRESENTATION / 'baselines' / arm / 'oof-predictions.csv')
    return out


def main():
    reference = pd.read_csv(REPRESENTATION / 'oof-predictions.csv')
    assert len(reference) == 732 and reference.pid.is_unique
    values = pd.read_csv(VALUES).set_index('pid').loc[reference.pid]
    frame = reference[['pid', 'fold', *OLD]].copy()
    for key in NEW: frame[key] = values[key].to_numpy()
    assert np.isfinite(frame[NEW].to_numpy()).all()
    scores, alphas = [], {}
    for arm, (path, stored_path) in sources().items():
        features = load_features(path)
        x = np.stack([features[p] for p in reference.pid]); assert np.isfinite(x).all()
        stored = pd.read_csv(stored_path); assert stored.pid.equals(reference.pid) and stored.fold.equals(reference.fold)
        pred, _, fold, _ = decode(x, frame[OLD].to_numpy(float))
        assert np.array_equal(fold, reference.fold.to_numpy()), arm
        np.testing.assert_allclose(pred, stored[[f'{arm}__{k}' for k in OLD]].to_numpy(), rtol=1e-7, atol=1e-9, err_msg=arm)
        pred, _, fold, chosen = decode(x, frame[NEW].to_numpy(float))
        assert np.array_equal(fold, reference.fold.to_numpy()), arm
        alphas[arm] = chosen
        for j, key in enumerate(NEW):
            frame[f'{arm}__{key}'] = pred[:, j]
            truth = frame[key].to_numpy()
            scores.append(dict(arm=arm, descriptor=key, n=len(frame), rho=spearmanr(truth, pred[:, j]).statistic,
                               r2=1 - np.square(truth - pred[:, j]).sum() / np.square(truth - truth.mean()).sum()))
        print(arm, 'reproduced stored 1/d² OOF; 5 Å rho', [round(s['rho'], 3) for s in scores[-2:]], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=OLD).to_csv(OUT / 'oof-predictions.csv', index=False)
    pd.DataFrame(scores).to_csv(OUT / 'decoding-statistics.csv', index=False)
    (OUT / 'provenance.json').write_text(json.dumps(dict(
        n=len(frame), values=str(VALUES), values_sha256=sha(VALUES),
        reference_oof=str(REPRESENTATION / 'oof-predictions.csv'), reference_oof_sha256=sha(REPRESENTATION / 'oof-predictions.csv'),
        features={arm: dict(path=str(p), sha256=sha(p)) for arm, (p, _) in sources().items()},
        protocol='same nested 5x3 ridge, alpha grid, train-fold scaling and outer folds as the other descriptors; '
                 'stored b_contact_invd2/_z OOF predictions reproduced from the same features before fitting',
        selected_alphas=alphas), indent=2) + '\n')
    print(pd.DataFrame(scores).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
