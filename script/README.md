# Experiment commands

Run from the repository root. See [data preparation](../dataset/build/README.md) and [checkpoints](../model/README.md).

```bash
bash script/00_setup_env.sh
bash script/00_setup_env.sh --check
conda activate voxbind
python -m dataset.build all
python task1-affinity_regression/main.py model=ab7v2p1_clean
python task1-affinity_regression/baselines/baseline.py --all --dry-run
python script/generation.py train --mode all --gpus 0,1
python script/generation.py sample exps/task2/voxbind_density_fusion --gpus 0,1
bash script/05_evaluate.sh exps/task2/voxbind_density_fusion/samples/samples_test100
```

Generator training and sampling accept `--dry-run` to compose configurations without launching GPU jobs. Use `--crops`, `--encoder` and `--warm-start` for custom inputs. Sampling takes the checkpoint directory as its first positional argument. Each run needs a new output folder. Use `--out samples_repeat` to repeat sampling without overwriting the previous run. Evaluation uses the voxeval environment and requires the full receptor test set for docking.

For fusion training alone, `--warm-start` takes precedence. Otherwise the launcher looks for `checkpoint.pth.tar` in the following directories in order.

1. `exps/task2/voxbind_base/`
2. `exps/task2/gen_voxbind_base_ep350/`
3. `model/voxbind_sig0.9_crossdocked/`

Use `--mode all` for a fresh run. It checks both output directories and the encoder and crop inputs before starting base training. Existing configurations and checkpoints are protected. For a completed base, run only the fusion stage.

```bash
python script/generation.py train --mode fusion --gpus 0 --warm-start exps/task2/voxbind_base/checkpoint.pth.tar
```

## Resuming training

Resume an interrupted base run from the repository root. For fusion, replace `voxbind_base` with `voxbind_density_fusion`.

```bash
(cd task2-ligand_generation && python -m torch.distributed.run --standalone --nproc_per_node=1 train_ddp.py "resume=$PWD/../exps/task2/voxbind_base")
```

Use the Hydra override `resume=/absolute/path/to/run` on the training entry point. The run must contain `cfg.yaml` and `checkpoint.pth.tar`. The next epoch follows the saved epoch. An explicit `num_epochs` sets the total training target, and `resume_epoch` overrides the starting epoch. Existing training settings are read before any file is written. New checkpoints contain live and EMA weights. Inference prefers EMA. An older EMA-only checkpoint cannot recover the original live weights, so training resumes approximately with a warning.

## Affinity tables

`python script/method_results.py` checks the [bundled CSVs](../results/README.md) without experiment files. Use `--rebuild` only when the full archived runs are present.

