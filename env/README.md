# Environments

Two environments run the pipeline, one for training and one for evaluation:

| Env | Python | Runs | Spec | Lock |
|---|---|---|---|---|
| `voxbind` | 3.10 | pretraining, affinity probes, ligand generation | `voxbind.environment.yml` | `voxbind.conda-lock.yml` |
| `voxeval` | 3.10 | QED/SA/diversity, AutoDock Vina 1.2.2, PoseCheck 1.3.1, PoseBusters 0.6.5 | `voxeval.environment.yml` | `voxeval.conda-linux-64.lock` + `voxeval.pip.lock.txt` |

`bash script/00_setup_env.sh` builds both, and `docker build -t voxbind:env .` builds an image that holds both. The
locks are rendered for linux-64.

The native installer needs Conda, Mamba or Micromamba. Install `conda-lock` on PATH or create the helper environment with `conda create -y -n _condalock -c conda-forge conda-lock`. A fresh training installation also runs `pip install -e .` to install the project and gdown.

The default setup installs MMseqs2 17.b804f from Bioconda in a separate prefix under `task1-affinity_regression/baselines/_tools/mmseqs`. An existing working binary is kept. To install only that tool run `bash script/00_setup_env.sh mmseqs`. The read-only `--check` command checks training imports, CUDA availability, evaluation versions and MMseqs2. CUDA availability is informational on CPU machines.

PoseCheck 1.3.1 declares pandas 2.0.0. The evaluation lock preserves pandas 2.3.3 from the experiments and installs PoseCheck without dependency resolution. Expect this pandas conflict in `pip check`. New installations include seaborn 0.13.2. Existing environments are left unchanged.

## voxeval

Every generated-ligand metric runs in this one interpreter. Three constraints shape it:

- PoseBusters 0.6.5 needs RDKit 2024.9 or newer.
- Vina 1.2.2, the docking version of the paper, has no wheel, and conda-forge's Python 3.10 build needs
  Boost 1.74, which no conda RDKit from 2024.9 on can share.
- So RDKit comes from PyPI, whose wheel carries its own Boost, and Vina 1.2.2 is built from its sdist
  against conda-forge's boost-cpp 1.74. The build writes the `vina/version.py` that Vina's release
  workflow writes and uses setuptools < 66, which still accepts the sdist's `python_requires`; the
  source is unchanged. `build_voxeval` in `script/00_setup_env.sh` does this.

On 2026-10-09 it was checked against the two environments it replaced (voxdock for Vina and QED/SA,
moleval for the pose tools) on 18 molecules, AR samples and crystal ligands in three pockets. Vina
score and minimize, QED, PoseBusters and PoseCheck's clashes and interactions were identical. SA
matched voxbind's RDKit 2024.03.6, where the paper's QED and SA come from, on all 18, where voxdock
differed on one. Vina dock differed by at most 0.044, within its run-to-run noise. PoseCheck strain
had the same median; one molecule moved from 23.4 to 35.8 with the RDKit version.

## Rebuild

```bash
bash script/00_setup_env.sh                    # training, evaluation and MMseqs2
bash script/00_setup_env.sh --check
# Remove and recreate voxeval only when needed
bash script/00_setup_env.sh --rebuild voxeval

# voxbind by hand (needs conda-lock)
conda-lock install -n voxbind env/voxbind.conda-lock.yml
conda run -n voxbind pip install -e .          # from the repo root
```

To change voxbind, edit `voxbind.environment.yml` and re-lock:

```bash
conda-lock lock -f env/voxbind.environment.yml -p linux-64 --lockfile env/voxbind.conda-lock.yml
```

To change voxeval, edit `voxeval.environment.yml`, rebuild, check the evaluation against the old one,
and export the pair again (`micromamba env export --explicit --md5` for the conda layer, the PyPI
packages minus vina, AutoDockTools_py3 and posecheck for the pip layer).

## Docker

Run from the repository root. Mount the data, checkpoints and outputs separately to keep the installed MMseqs2 executable visible.

```bash
docker build -t voxbind:env .
docker run --rm voxbind:env bash script/00_setup_env.sh --check
mkdir -p dataset/data exps
docker run --rm -it --gpus all --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/dataset/data:/workspace/VoxBind/dataset/data" \
  -v "$PWD/model:/workspace/VoxBind/model:ro" \
  -v "$PWD/exps:/workspace/VoxBind/exps" voxbind:env bash
```
