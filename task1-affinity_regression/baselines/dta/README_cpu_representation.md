# DeepDTA CPU refit for uncertainty decoding

`run_deepdta_cpu_representation.py` runs the repository's DeepPurpose CNN/CNN recipe on CL123 train/validation (1559/410), then extracts features for all 733 CL3 test complexes. This is a new seed-0 CPU refit, not recovery of the manuscript checkpoint; the existing `metrics.json` and historical predictions are retained.

- DeepPurpose 0.1.5, original CNN architecture and mixed precision (double-precision convolutions and float32 FC layers), hidden MLP [1024,512], dropout 0.1, MSE, Adam lr 1e-3, batch 256, 100 epochs.
- Select the minimum validation MSE checkpoint; never pass the test set to training.
- Set the requested seed after importing DeepPurpose, because that package resets RNGs during import. The old runner seeded before importing DeepPurpose, so bitwise reproduction of its nominal seed is not assumed.
- Save 512-dimensional concatenated ligand/protein CNN embeddings, before the affinity MLP. These encoders were trained with affinity supervision on CL123 train, unlike the independently pretrained frozen CoE/CoDE representations; record this distinction in the figure caption.
- Preserve run configuration, versions, code/input/split hashes, validation learning curve, selected checkpoint, all train/val/test predictions and embeddings.

The isolated environment `$DEEPDTA_VENV` (a `python -m venv --system-site-packages` venv over the voxbind env) uses the existing voxbind PyTorch and adds DeepPurpose's CNN dependencies without modifying the shared environment. DGL and Ax are optional for other encoders/tuning and are not needed by this CNN path.

From the repository root (`python` is the voxbind env):

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  $DEEPDTA_VENV/bin/python -u task1-affinity_regression/baselines/dta/run_deepdta_cpu_representation.py
```

Default output: `exps/task1/DeepDTA/cpu-refit-cl123-seed0-20260921/`. The runner refuses to overwrite an existing `run.json`; use a new `--out` directory for another run. `progress.json` is updated after each epoch. After the run completes:

```bash
(cd figures && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -m _parts.fig_uncertainty.decode_baseline \
  --name DeepDTA \
  --features ../exps/task1/DeepDTA/cpu-refit-cl123-seed0-20260921/test-representations.npz \
  --provenance ../exps/task1/DeepDTA/cpu-refit-cl123-seed0-20260921/run.json \
  --layer 'CNN drug/protein concatenation before affinity MLP (256+256)')
```

Decoder output: `figures/fig-uncertainty/representation/baselines/DeepDTA/`. The same 732 complete cases, target order, nested 5×3 ridge and outer folds as the saved CoE/CoDE analysis are enforced. Missing IDs or scalar affinity logits cause an error.

Upstream source: [DeepPurpose](https://github.com/kexinhuang12345/DeepPurpose), [CNN encoder](https://github.com/kexinhuang12345/DeepPurpose/blob/master/DeepPurpose/encoders.py), [DTI training](https://github.com/kexinhuang12345/DeepPurpose/blob/master/DeepPurpose/DTI.py). Actual installed-source hashes are saved with the run; master URLs are explanatory references rather than pinned provenance.
