# Blending Experimental Electron Density Information to Protein-Ligand Interaction

[![arXiv](https://img.shields.io/badge/arXiv-2610.14862-b31b1b.svg)](https://arxiv.org/abs/2610.14862)

Official implementation of **CoDE**, the **Co**ordinate and **D**ensity **E**ncoder, from [Blending Experimental Electron Density Information to Protein-Ligand Interaction](https://arxiv.org/abs/2610.14862) (ICLR 2027)

![CoDE method overview](https://seonghyun26.github.io/hyun/assets/img/publications/_preprint_CoDE.png)

We pre-trained CoDE on approximately 100K protein–ligand complexes using masked reconstruction of atomic occupancy and electron density features. We then evaluated CoDE on binding affinity regression and structure-based drug design.

## Table of Contents

1. [Tasks](#tasks)
2. [Evaluation](#evaluation)
3. [How to Use](#how-to-use)
4. [Data, Baselines and Tools](#data-baselines-and-tools)
5. [License and Citations](#license-and-citations)

## Tasks

### Task Table

| Task | Data | Evaluation |
|---|---|---|
| Pretraining | PLINDER 2024-06/v2 without the proteins of every test set below (`CoDE_pretrain_v1`) | masked reconstruction |
| Binding-affinity regression | [LP-PDBBind](https://github.com/THGLab/LP-PDBBind) complexes with a [PDBe](https://www.ebi.ac.uk/pdbe/) density map, ligand and pocket RSCC ≥ 0.8, Kd/Ki only (3,850 train, 817 validation, 1,320 test) | frozen encoder + MLP probe, Pearson r, Spearman ρ, RMSE |
| Ligand generation | [CrossDocked2020](https://doi.org/10.1021/acs.jcim.0c00411) with the [TargetDiff](https://arxiv.org/abs/2303.03543) split | Vina, QED, SA, diversity, PoseCheck and PoseBusters on the 79 test pockets with a density map |

### Test Sets

| Test set | Complexes | Definition |
|---|---|---|
| FULL | 1,320 | test split of `lp_edrscc_v2` |
| CL3 | 733 | test split of the LP-PDBBind CL1–3 cleaned split |
| CL3-ID60 | 454 | CL3 test complexes below 60% sequence identity to the training proteins |
| CL3-ID30 | 262 | CL3 test complexes below 30% sequence identity to the training proteins |
| CASF-nontrain | 124 | [CASF-2016](https://doi.org/10.1021/acs.jcim.8b00545) core complexes outside the training split |
| CASF-clean | 92 | CASF-2016 core complexes outside the training and validation splits |

`CoDE_pretrain_v1` removes every PDB entry of these test sets and of the CrossDocked test pockets, and every protein whose sequence matches one of theirs ([DIAMOND](https://github.com/bbuchfink/diamond), 100% identity over at least 80% of the shorter sequence).

## Evaluation

### Evaluation Tools

For affinity regression, we report Pearson correlation, Spearman correlation and RMSE across seeds. The [per-method CSVs](results/task1-affinity/methods/) separate training splits from evaluation sets. See the [column definitions](results/README.md#affinity-results-by-method) for seed counts and data sources.

For ligand generation, we evaluate molecular properties with RDKit and use the following tools on the 79 test pockets with density maps.

| Tool | Version | Env (python) | What it produces |
|---|---|---|---|
| [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina) | 1.2.2 | `voxeval` (3.10) | `score_only`, `minimize` and `dock` affinities (kcal/mol) |
| [PoseCheck](https://github.com/cch1999/posecheck) | 1.3.1 | `voxeval` (3.10) | steric clashes, UFF strain energy, ProLIF interaction profile |
| [PoseBusters](https://github.com/maabuu/posebusters) | 0.6.5 | `voxeval` (3.10) | validity in `dock` mode (20 graded checks) |

### Drug Design Viewer

Open the [Drug Design Viewer](https://huggingface.co/spaces/hyunnnnnnnn/drug-design-viewer) to browse the generated ligands pocket by pocket, one per method, with their Vina, QED/SA and PoseCheck/PoseBusters numbers.

![Drug Design Viewer](figures/assets/drug-design-viewer.png)

## How to Use

### Quick Start

The [final affinity tables](results/task1-affinity/methods/) are included in Git. Run `python script/method_results.py` to check them without downloading datasets or running experiments.

See the [paper figure guide](figures/README.md) for rendering instructions.

Step 2 uses GPU 0 with 8 accumulation steps and a backward loss multiplier of 0.25 to preserve the gradient scale of the four-GPU run. To reproduce the four-GPU schedule with the same global batch size of 128, run `python task1-affinity_regression/main.py model=ab7v2p1_clean model.pretrain.gpus=0-3 'model.pretrain.overrides=["accum_steps=2"]'`.

Run these commands from the repository root. See the [environment guide](env/README.md) for Conda, conda-lock and MMseqs2. Follow the [data preparation guide](dataset/build/README.md) before training. The [affinity configuration guide](task1-affinity_regression/configs/README.md) describes model presets and GPU selection.

```bash
# 1. Environment setup

bash script/00_setup_env.sh
bash script/00_setup_env.sh --check
conda activate voxbind
python -m dataset.build all

# 2. Pretrain CoDE and evaluate frozen features on the affinity splits

python task1-affinity_regression/main.py model=ab7v2p1_clean

# 3. List affinity baselines and preview a run

python task1-affinity_regression/baselines/baseline.py --list
python task1-affinity_regression/baselines/baseline.py --baselines get,profsa --dry-run

# 4. Train the base generator, then the CoDE fusion model

python script/generation.py train --mode all --gpus 0 --encoder model/CDG_v2/checkpoint_e0025.pth.tar

# 5. Sample from the fusion model

python script/generation.py sample exps/task2/voxbind_density_fusion --gpus 0

# 6. Evaluate the 79 test pockets with density

bash script/05_evaluate.sh exps/task2/voxbind_density_fusion/samples/samples_test100
```

Step 4 requires the [CDG_v2 encoder and matching cfg.yaml](model/README.md) before launching. The affinity preset in step 2 trains a different encoder. To train only the baseline, use `python script/generation.py train --mode base --gpus 0`. See the [generator commands](script/README.md) for warm starts. W&B logging is off by default.

To run step 6 directly in the `voxeval` environment, use the same directory argument.

```bash
python task2-ligand_generation/evaluation/eval.py exps/task2/voxbind_density_fusion/samples/samples_test100 \
    --metrics quality,vina,posecheck,posebusters --workers 8
```

For individual datasets, replace `all` with `pretrain`, `task1` or `task2`. The [checkpoint guide](model/README.md) lists the required local files. The pretrained weights are pending release on [Hugging Face](https://huggingface.co/hyunnnnnnnn/CoDE). Runs and logs go to `exps/{pretrain,task1,task2}/`. Final affinity CSVs stay in [results](results/README.md). Step 2 reuses completed pretraining runs. For pretraining alone, see the [encoder presets](pretrain/configs/README.md). Step 3 prints commands without starting training. Configure the [baseline environments](task1-affinity_regression/baselines/README.md) before removing `--dry-run`. In steps 5 and 6, substitute your checkpoint and sample directories. The sampling example uses the test split. Evaluation defaults to the 79 pockets with density maps.

## Data, Baselines and Tools

### Data

| Data | Used for | License |
|---|---|---|
| [PLINDER](https://github.com/plinder-org/plinder) 2024-06/v2 | pretraining corpus | Apache-2.0 (PLINDER-curated), CC BY 4.0 (BindingDB-curated), CC BY-SA 4.0 (ChEMBL-imported) |
| [wwPDB](https://www.wwpdb.org) structures, [PDBe](https://www.ebi.ac.uk/pdbe/) density maps | coordinates and density channels | CC0-1.0 |
| [PDBbind](http://www.pdbbind.org.cn) v2020, [CASF-2016](https://doi.org/10.1021/acs.jcim.8b00545) | affinity labels, CASF test sets | PDBbind+ user agreement: registration required, no redistribution |
| [LP-PDBBind](https://github.com/THGLab/LP-PDBBind) | affinity splits | UC Regents academic license |
| [CrossDocked2020](https://doi.org/10.1021/acs.jcim.0c00411) v1.1, [TargetDiff](https://github.com/guanjq/targetdiff) split | generation training and test pockets | none stated for the dataset |

### Baselines

<table>
  <tr><th>Role</th><th>Method</th><th>License</th></tr>
  <tr><td rowspan="15">Binding affinity baselines</td><td>DeepDTA, via <a href="https://github.com/kexinhuang12345/DeepPurpose">DeepPurpose</a></td><td>BSD-3-Clause</td></tr>
  <tr><td>MolTrans, via <a href="https://github.com/kexinhuang12345/DeepPurpose">DeepPurpose</a></td><td>BSD-3-Clause</td></tr>
  <tr><td><a href="https://arxiv.org/abs/2606.03422">HonestAffinity</a>, our reimplementation</td><td>Apache-2.0 (this repository)</td></tr>
  <tr><td><a href="https://github.com/recursionpharma/nesso">Nesso-1</a>, open weights</td><td>Apache-2.0</td></tr>
  <tr><td><a href="https://arxiv.org/abs/2604.23115">HBGSA</a>, our reimplementation</td><td>Apache-2.0 (this repository)</td></tr>
  <tr><td>EGNN, via <a href="https://github.com/guanjq/targetdiff">TargetDiff</a></td><td>MIT</td></tr>
  <tr><td>EGNN + <a href="https://github.com/guanjq/targetdiff">TargetDiff</a></td><td>MIT</td></tr>
  <tr><td><a href="https://github.com/THUNLP-MT/GET">GET</a></td><td>MIT</td></tr>
  <tr><td><a href="https://github.com/hyukjunlim/CheapNet">CheapNet</a></td><td>MIT</td></tr>
  <tr><td><a href="https://openreview.net/forum?id=qH9nrMNTIW">IPNet</a> (IPDiff)</td><td>MIT</td></tr>
  <tr><td><a href="https://github.com/oxpig/AEV-PLIG">AEV-PLIG</a></td><td>BSD-3-Clause</td></tr>
  <tr><td><a href="https://github.com/chao1224/GeoSSL">GeoSSL</a></td><td>MIT</td></tr>
  <tr><td><a href="https://github.com/wengong-jin/DSMBind">DSMBind</a></td><td>MIT</td></tr>
  <tr><td><a href="https://github.com/fengshikun/BindNet">BindNet</a>, retrained here</td><td>none declared</td></tr>
  <tr><td><a href="https://github.com/bowen-gao/ProFSA">ProFSA</a></td><td>MIT</td></tr>
  <tr><td rowspan="7">Ligand generation baselines</td><td><a href="https://github.com/luost26/3D-Generative-SBDD">AR</a></td><td>MIT</td></tr>
  <tr><td><a href="https://github.com/pengxingang/Pocket2Mol">Pocket2Mol</a></td><td>MIT</td></tr>
  <tr><td><a href="https://github.com/arneschneuing/DiffSBDD">DiffSBDD</a></td><td>MIT</td></tr>
  <tr><td><a href="https://github.com/guanjq/targetdiff">TargetDiff</a></td><td>MIT</td></tr>
  <tr><td><a href="https://github.com/bytedance/DecompDiff">DecompDiff</a></td><td>CC BY-NC 4.0</td></tr>
  <tr><td><a href="https://github.com/prescient-design/voxbind">VoxBind</a></td><td>Apache-2.0</td></tr>
  <tr><td><a href="https://arxiv.org/abs/2511.15906">FuncBind</a></td><td>Apache-2.0</td></tr>
</table>

### Tools

| Tool | Used for | License |
|---|---|---|
| [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina) | docking | Apache-2.0 |
| [Meeko](https://github.com/forlilab/Meeko) | ligand preparation for Vina | LGPL-2.1 |
| [Open Babel](https://github.com/openbabel/openbabel) | bond perception, format conversion | GPL-2.0 |
| [RDKit](https://github.com/rdkit/rdkit) | chemistry, QED, SA | BSD-3-Clause |
| [PoseCheck](https://github.com/cch1999/posecheck) | clashes, strain energy, interactions | MIT |
| [PoseBusters](https://github.com/maabuu/posebusters) | pose validity checks | MIT |
| [DIAMOND](https://github.com/bbuchfink/diamond) | sequence search for decontamination | GPL-3.0 |
| [gemmi](https://github.com/project-gemmi/gemmi) | electron-density maps | MPL-2.0 |

## License and Citations

### License

CoDE uses the [Apache License 2.0](LICENSE.txt). Third-party implementations retain their upstream licenses. The TargetDiff evaluation code uses MIT. The reconstruction utilities derived from liGAN through TargetDiff use GPL-2.0. See the tables above for dataset and baseline terms.

### Citations

If you use CoDE, please cite [our paper](https://arxiv.org/abs/2610.14862).

```bibtex
@article{park2026blending,
  title   = {Blending Experimental Electron Density Information to Protein-Ligand Interaction},
  author  = {Park, Seonghyun and Chen, Shuan and Choong, Jun Jin and Kuno, Noboru and Lee, Gyubok and
             Madhawa, Kaushalya and Ozawa, Keisuke and Shindo, Hikaru and Ahn, Sungsoo},
  journal = {arXiv preprint arXiv:2610.14862},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.14862}
}
```
