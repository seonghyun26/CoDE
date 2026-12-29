# Affinity baselines

Run these commands from `task1-affinity_regression/baselines`. The runner needs NumPy and SciPy for scoring. Native trainers use their own Conda environments.

```bash
python baseline.py --list
python baseline.py --all --stages featurize,train_eval --dry-run
python baseline.py --baselines get,egnn --splits lp_edrscc_v2_cl123 --seeds 0,1 --gpus 4
python baseline.py --baselines zero_shot --stages featurize,train_eval
python baseline.py --all --eval-only --output-dir /tmp/affinity-scores
python baseline.py --all --eval-only --archive ../../exps/task1/baselines --output-dir /tmp/affinity-replay
```

The default stage is `train_eval` and expects prepared features. Include `featurize` to rebuild them.
The default splits are `lp_edrscc_v2` and `lp_edrscc_v2_cl123`. Use `--splits` to select other frozen manifests.
`--output-dir` redirects normalized predictions and score CSVs. Training still writes native features, logs and checkpoints in each model's usual folders.

## Execution

- `benchmark.py` checks the train, validation and test IDs in each frozen manifest and defines evaluation cohorts. Models receive the same split names and resolve them through the repository's data paths.
- `adapters.py` holds each model's mode, script, variant selection, native prediction paths and readers. BindNet fine-tuning needs its pretrained checkpoint and has no separate CASF runner.
- `baseline.py` schedules one script family per GPU. Variants share preprocessing. Trained models and frozen probes use the requested seeds. DSMBind and Nesso predict once and use seed 0 as the result key.
- `training.py` runs the shared Python loop over variants, splits and seeds. The `trainers/` package adapts calls to each model's native Python environment. Use `--conda-envs` to select the environment directory and `--wandb-mode` for logging. Run `python baseline.py --help` for BindNet checkpoint and training options.
- `evaluate.py` aligns predictions by complex ID and reports the number of scored items. Training requires each requested cohort and seed. Scoring and cache reuse require at least the sample count in the bundled evaluated row for that method, split and cohort. This preserves model-specific exclusions. Without a published row, the full cohort is required. Constant predictions or labels cannot produce a valid correlation. Rescoring reads native predictions first, then fills absent seeds from `exps/task1/baselines/preds`. Use `--archive` to read only the specified archive. Missing scores and missing predictions within a cohort are reported separately. A method with no predictions fails.

## Adding a baseline

Register its mode, family, variant and prediction reader in `adapters.py`. Add a `Trainer` in `trainers/` and register it in `TRAINERS`. Implement `prepare(splits)` for preprocessing and `fit_predict(seeds)` for a training split. Use `batched = True` for trainers that write multiple seeds together. Zero-shot models implement `predict()` once. Each native model retains its minibatch loop, optimizer, early stopping and checkpoint format.

See [native models and environments](NATIVE.md). The runner invokes no shell scripts. The GET family now receives seed 0 explicitly. Its old launcher dropped zero-valued arguments and used seed 12 for that run.

## Included baseline sources

The Python trainers use the local implementations below. The integration code
in each `_edrscc/` directory is maintained here. The upstream source revisions
are pinned for provenance.

- [BindNet](https://github.com/fengshikun/BindNet/tree/afb90dcc2b0243d3e2e9d9a383c25b3c250d855f) includes local affinity regression fixes.
- [CheapNet](https://github.com/hyukjunlim/CheapNet/tree/de9e5b3c30d6e9f707250e370d8fad076d3e571e) supplies the cross-dataset model and the ATOM3D library used for LEP.
- [IPDiff](https://github.com/YangLing0818/IPDiff/tree/00ed07847976c4376e8b3cf7b5373ac81d399824) supplies IPNet. Place the [upstream weights](https://raw.githubusercontent.com/YangLing0818/IPDiff/00ed07847976c4376e8b3cf7b5373ac81d399824/pretrained_models/ipnet) at `task1-affinity_regression/baselines/ipdiff/pretrained_models/ipnet`.

Datasets, model weights and per-seed predictions stay local. DecompDiff remains a Git submodule.
