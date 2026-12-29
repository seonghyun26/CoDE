# Task 2 · de novo ligand generation

VoxBind (walk-jump sampling over a voxel denoiser), optionally conditioned on a frozen
density encoder from `exps/pretrain/` or `model/`.

```
train.py, train_ddp.py        denoiser training (single GPU / DDP)
sample.py, sample_from_file.py   walk-jump sampling for the CrossDocked split / a given pocket
configs/                      Hydra configs; generator recipes are experiment presets (configs/README.md)
evaluation/                   eval.py and one module per metric: quality, vina, posecheck, posebusters;
                              TargetDiff's evaluation code is vendored in evaluation/targetdiff/
scripts/                      data preparation and post-hoc analyses
exps/                         generator runs (not in git)
```

Run from the repository root in the `voxbind` environment.

```bash
python script/generation.py train --mode all --gpus 0,1,2,3
python script/generation.py sample exps/task2/voxbind_density_fusion --gpus 0,1,2,3
```

See [generator configs](configs/README.md) for named presets and overrides.
Evaluate a sampling run in the `voxeval` environment (Vina 1.2.2, PoseCheck, PoseBusters; see
`env/README.md`). The defaults are the paper's protocol: the whole receptor, exhaustiveness 32 and
the 79 pockets with density.

```bash
cd task2-ligand_generation
python -m evaluation.eval exps/<run>/samples/<sampling> --metrics quality,vina,posecheck,posebusters
python -m evaluation.eval <out_dir> --meta <baseline>.pt     # a baseline in TargetDiff's meta format
```

Each target gets `eval.json`; the run gets `eval_results.json`, whose `table3` holds the Table 3
numbers. `bash script/05_evaluate.sh RUN_DIR` from the repository root runs the same with the environments resolved for you.
