# Nesso-1 uncertainty representation decoding

This experiment uses the same public Nesso v1.0.0 checkpoint as the earlier affinity baseline, without local model training. Weights are pinned to Hugging Face `recursionpharma/nesso` commit `1896c84c7186c506c7efd79051480809d51098bf`. The source code is pinned to GitHub commit `6c72f66720d9d3447fd73c515cda963e39128b1f`; the source archive, environment and executed scripts are retained with the run.

**Affinity leakage:** the original manuscript flags overlap with affinity pretraining data. Display this model as `Nesso-1†`, with the dagger defined in the caption. It is an additional reference, not the leakage-free sequence baseline (DeepDTA remains that baseline).

## Paths

- Public weights, CCD and ESM cache: `model/baselines/Nesso-1/`
- Experiment: `exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921/`
- Environment: `$NESSO_VENV` (system-site-packages venv over the voxbind env, isolated additional dependencies; build it with `python -m venv --system-site-packages $NESSO_VENV` and install the pinned Nesso source plus its extra dependencies there)
- Decoder: `figures/_parts/fig_uncertainty/decode_baseline.py` (run from `figures/` as `python -m _parts.fig_uncertainty.decode_baseline`)
- Figure: `figures/fig-uncertainty/motivation/uncertainty-combined-contactb-combined.{png,pdf}` (left panel, complex contact B factor)

## Fixed feature protocol

The official `--save_metadata` output contains the final refined trunk Pairformer `z` (128 channels), before the affinity modules. Following the upstream `tutorial/extract_features.py`, slice protein–protein (`z_pp`), protein–ligand (`z_pl`) and ligand–ligand (`z_ll`) blocks. Average each block over both pair axes and concatenate in that order, producing 384 dimensions. This pooling was fixed before decoding. The official bfloat16 metadata is cast to float32 before averaging.

`extract_uncertainty_representation.py` only replaces the output writer; it does not change model forward, weights or inference inputs. Pooling exactly matched the upstream feature extraction helper on two benchmark complexes (`pooling-verification.json`). Set `NESSO_SAVE_FULL=1` to retain full tensors for verification. Normally only the pooled representation and affinity/entropy outputs are stored.

Inputs follow `build_inputs.py`: protein chain sequences from PDB ATOM records plus ligand SMILES; if there are more than five protein chains, retain chains represented in the pocket. No experimental B factors, occupancy values, density maps or ligand crystal coordinates are supplied to Nesso. The model uses its default two-stage learned pocket refinement (22 Å, token budget 256), five recycles, `bf16-mixed`, no cuEquivariance kernels and inference seed 42.

One default RDKit conformer generation failed (`4mdn`, Bad Conformer Id). The same SMILES was embedded with random-coordinate distance geometry, relaxed torsion/basic-knowledge preferences and enforced chirality, seed 42. The generated conformer's canonical isomeric SMILES matched the input after assigning stereochemistry from 3D. No experimental coordinates were used. The supported YAML `conformer` input supplied this generated conformer. Exact settings and generated files are retained under `conformer-repair/`; this is an explicit preprocessing exception.

## Run and resume

Commands use `python` from the voxbind env and run from the repository root. After installing the pinned source in the isolated environment and downloading the public weights:

```bash
python task1-affinity_regression/baselines/nesso/build_inputs.py \
  --split lp_edrscc_v2_cl123 \
  --out_dir exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921/yamls

CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
NESSO_GPU_MEMORY_FRACTION=0.16 \
$NESSO_VENV/bin/python task1-affinity_regression/baselines/nesso/extract_uncertainty_representation.py predict \
  exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921/yamls \
  --out_dir exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921/inference \
  --checkpoint model/baselines/Nesso-1/v1.0.0 \
  --ccd model/baselines/Nesso-1/ccd.pkl \
  --cache model/baselines/Nesso-1/cache \
  --accelerator gpu --devices 1 --no_kernels --num_workers 2 --seed 42 --save_metadata
```

Once preprocessing/ESM generation is complete, `run_prepared_uncertainty.py` can split the prepared manifest across devices. Stop any prior whole-manifest prediction process before launching shards; never run overlapping assignments. This reuses the same conformers/ESM tensors and model forward. Four workers use `--shard 0`, `1`, `2`, `3`, all with `--shards 4`, and distinct `CUDA_VISIBLE_DEVICES`. Completed outputs are skipped. Each worker's GPU allocator is capped at 16% of total device memory. These are four execution shards, **not four independently trained seeds**. Official conformer selection and random rigid augmentation are retained; dataset index and worker RNG depend on execution order. Exact initial/shard record orders are in `execution-shards.json`. This is a new extraction from the same weights, not a bitwise reproduction of the earlier affinity run.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
$NESSO_VENV/bin/python task1-affinity_regression/baselines/nesso/run_prepared_uncertainty.py \
  --run-dir exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921 \
  --shard 0 --shards 4
```

After all 733 cases, including preprocessing repairs, are complete:

```bash
python task1-affinity_regression/baselines/nesso/collect_uncertainty_representation.py \
  --run-dir exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921

(cd figures && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
python -m _parts.fig_uncertainty.decode_baseline \
  --name Nesso-1 \
  --features ../exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921/test-representations.npz \
  --provenance ../exps/task1/Nesso-1/uncertainty-cl3-v1.0.0-seed42-20260921/run.json \
  --layer 'Final Pairformer mean(z_pp) + mean(z_pl) + mean(z_ll), 384-D')

python figures/draw.py fig-uncertainty-combined
```

The collector refuses incomplete cohorts. The decoder verifies the same 732 complete CL3 cases, target values and outer folds as CoE/CoDE, uses the existing nested 5×3 ridge alpha selection and train-fold scaling, and records hashes. Random-complex folds within CL3 do not establish protein-family-disjoint generalization. Probe decodability is distinct from calibrated predictive uncertainty or causal use of uncertainty for affinity improvement.
