# Task 1 · binding-affinity regression

Does a frozen density encoder predict binding affinity better than a coordinates-only one?
Every number comes from the same three steps: load a pretrained checkpoint and freeze it, pool its
tokens into one feature vector per complex, then train a small MLP head on each split's train set
(early-stopped on its val set) and score it on that split's test sets.

```bash
python task1-affinity_regression/main.py model=ab7v2p1_clean                 # every split (data=lp_pdbbind)
python task1-affinity_regression/main.py model=ab7v2p1_clean data=sixset     # the six test sets of Table 1
python task1-affinity_regression/main.py model=ab7v2p1_clean --dry-run       # print what would run
```

`configs/README.md` describes the configs and the stages; the results go to
`exps/task1/<model.name>/<data.name>.{csv,json}`. Every task 1 result, ours and the
baselines', is under `exps/task1/` (`src/paths.py` names the folders).

```
main.py               pretraining → features → test sets, for one model and one data config
configs/
  main.yaml           the run keys (gpu, num_workers, out_dir) and the default data protocol
  model/              one encoder per file: its pretraining run, input condition, readouts and heads
  data/               one protocol per file: the splits, each split's test sets, the seeds
src/
  paths.py            the data and result folders every task 1 script uses (standard library only)
  config.py           configs/ composed and checked
  encoder.py          load a checkpoint, forward its tokens, pool them (the readouts)
  voxels.py           the PDBbind voxel crops, laid out as the encoder's input
  density_match.py    the probe density on the encoder's pretraining scale
  cache.py            feature-cache names and the signature stored in each cache
  features.py         extract the features of every complex (python -m src.features --help)
  data.py             LP-PDBBind labels and the frozen splits as train / val / test arrays
  head.py             the MLP probe head and its training loop
  evaluate.py         a head per split and seed, scored on that split's test sets
evals/                CASF-2016, probe-head and readout studies
analysis/             representation similarity and the baseline representation dumps
log/                  extraction logs, log/<model.name>/ (not in git)
```

Features are cached in `dataset/data/pdbbind/features/`, one file per encoder, epoch and readout
(`{condition}_e{epoch}_v5_{name}{_readout}.pt`); an existing cache is reused.

The paper's six test sets are FULL, CASF-nontrain and CASF-clean (heads trained on `lp_edrscc_v2`)
and CL3, CL3-ID60 and CL3-ID30 (heads trained on `lp_edrscc_v2_cl123`); `data=lp_pdbbind` adds the
CL1 and CL2 splits, each with its own heads. Their split and cohort CSVs are in `voxbind/splits/`.

The affinity-uncertainty evaluation behind fig-uncertainty is in `figures/_parts/fig_uncertainty/`.
The external baselines' code is in `baselines/<baseline>/`; they are run and scored from here:

```bash
python task1-affinity_regression/baselines/baseline.py --status            # what has been scored
python task1-affinity_regression/baselines/baseline.py --baselines cheapnet  # train_eval, 5 seeds
python task1-affinity_regression/baselines/evaluate.py                     # rescore every baseline
```

Scores go to `exps/task1/baselines/<method>.csv`, the cross-method CASF-2016 and
novelty scores to `exps/task1/casf/`. `task1-affinity_regression/baselines/README.md` lists the baselines.
