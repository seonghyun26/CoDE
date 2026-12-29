# Configs

`main.py` composes one encoder from `model/` with one data protocol from `data/` (Hydra; any key
can be overridden on the command line as `key=value`):

```bash
python task1-affinity_regression/main.py model=ab7v2p1_clean                    # data=lp_pdbbind
python task1-affinity_regression/main.py model=ab7v2p1_clean data=sixset --stages features,evaluate
python task1-affinity_regression/main.py model=ab7v2p1_clean 'data.splits=[lp_edrscc_v2_cl123]' data.seeds=3
python task1-affinity_regression/main.py model=ab7v2p1_clean gpu=2 --dry-run    # print the commands
```

Each stage is skipped when its output exists: a finished run folder (`checkpoint_final.json`), a
feature cache, `<data.name>.json`. An unfinished run folder is resumed. `--force` redoes features
and evaluate.

## `main.yaml`

| Key | Default | Meaning |
|---|---|---|
| `model` | required | a file in `model/` |
| `data` | `lp_pdbbind` | a file in `data/` |
| `gpu` | first pretraining GPU, else 0 | the GPU for feature extraction and probe heads |
| `num_workers` | 0 | feature-extraction loader workers; with workers the pin-memory thread failed on every run so far, so a failed extraction is retried with 0 |
| `out_dir` | `exps/task1/<model.name>` | where the results go |

## `model/`: the encoder

`_base.yaml` holds what every encoder shares; a model file starts with `defaults: [_base, _self_]`.

| Key | Default | Meaning |
|---|---|---|
| `name` | required | run folder `exps/pretrain/<name>`; also tags its feature caches and results |
| `run_dir` | `exps/pretrain/<name>` | the encoder to evaluate, e.g. `model/CDG_v2` |
| `epoch` | `best` | checkpoint; `best` is the trainer's record (`checkpoint_final.json`, else `checkpoint_best.json`) |
| `condition` | required | encoder input, as in `python -m src.features --condition` |
| `features_args` | `[]` | more `src.features` arguments; paths relative to the repository |
| `pretrain` | none | `{experiment, gpus, overrides}` to train the encoder first (below) |
| `readouts` | the last-layer poolings below | how the frozen tokens become one vector |
| `heads` | `default`, `regularized` | probe heads, as `src.head.train_one` arguments |

`pretrain.experiment` is a preset in `pretrain/configs/experiment/`. `pretrain.gpus` is e.g. `0` or `0-3`; `pretrain.overrides` are Hydra overrides of the preset, e.g. `[bsz=8, accum_steps=4]`. Leave
out `pretrain` to evaluate an encoder trained elsewhere.

A readout has a `name`, a `pool`, a `layer` (default 0, the last block) or a list of `layers` (each is
scored by its val ρ on `data.select_split` and the best is kept), and a `head`: a name in `heads`, or a
dict that overrides the default head's arguments. Pools: `mean` (token mean), `max`, `meanstd` (mean
and std), `groupmean` (each channel group's mean) and `groupstats` (mean, std and per-group std). The
defaults are these pools on the last layer with the default head, so only the pooling varies. The
heads: `default` (two layers, dropout 0.1, the Table 1 probe) and `regularized` (z-scored features and
pK, three layers, dropout 0.5), e.g. `{name: gs7, pool: groupstats, layers: [6, 7, 8], head: regularized}`.


| Model | Encoder input | Condition |
|---|---|---|
| `ab7v2p1_clean` | atoms, density, gradmag (CoDE) | `atomblob_density_gradmag` |
| `ab7v2p1_clean_coe` | atoms (CoE) | `atomblob` |
| `ab7v2p1_clean_ID30` | as `ab7v2p1_clean`, pretrained without proteins at ≥ 30% identity to a CL3 test protein | `atomblob_density_gradmag` |
| `cdg_v2_preprint` | the preprint's recipe (appendix Table 6): PLINDER, 100M ChannelViT, atom-biased mask 0.75 | `atomblob_density_gradmag` |

Three of them change nothing about the encoder and only alter what it is *fed* at probe time, for the
question "what does CoDE do on a pocket with no experimental map?":

| Model | Density at probe time | Reads the encoder of |
|---|---|---|
| `ab7v2p1_clean_shufdens` | another complex's density and gradmag (`--shuffle_density 0`) | `ab7v2p1_clean` |
| `ab7v2p1_clean_maskdens` | zeroed (`--mask_density`) | `ab7v2p1_clean` |
| `cdg_v2_densitydrop075` | real, or zeroed with `model.name=…_maskdens`; this encoder was pretrained with the pair dropped on 75% of samples | its own run (preprint-era corpus) |

`--shuffle_density` pairs every complex with another complex's map in one seeded cycle over the pool,
so no complex keeps its own; the atom channels stay its own. A shuffled map is still a real X-ray map,
a zeroed one is a channel the encoder never saw during pretraining, and the dropout encoder is the one
that did — the three rows separate "reads this pocket's density" from "needs a density-shaped input".
The clean models belong to the clean-corpus campaign, the atomblob7 v2.1 recipe on CoDE_pretrain_v1 and the
design-choice ablations of the CoDE preprint's Table 2.

## `data/`: the protocol

| Key | Meaning |
|---|---|
| `name` | names the results, `<out_dir>/<name>.{csv,json}` |
| `splits` | the splits to train and score heads on, in order |
| `test_sets` | per split, its test sets: `null` for the split's own test set, or a pid file in `voxbind/splits/` |
| `seeds` | heads per split, seeds 0 … `seeds` − 1 |
| `select_seeds` | heads per candidate layer when a readout lists several |
| `select_split` | the split whose val ρ picks that layer |
| `drop_covalent` | drop covalent complexes |

Every split has its own train / val / test partition (`voxbind/splits/<split>.csv`), so each gets its
own heads: per seed, a head is trained on the split's train set, early-stopped on its val Spearman,
and scored on each of that split's test sets, with `task1-affinity_regression/baselines/evaluate.py`'s scoring. A cohort pid
outside the split's test set is scored too; one in the split's train set stops the run, and one in
its val set is logged (CASF-nontrain has 32 in the `lp_edrscc_v2` val set).

| Data | Splits | Test sets |
|---|---|---|
| `lp_pdbbind` | `lp_edrscc_v2`, `_cl1`, `_cl12`, `_cl123` | FULL, CASF-nontrain, CASF-clean, CL1, CL2, CL3, CL3-ID60, CL3-ID30 |
| `sixset` | `lp_edrscc_v2`, `_cl123` | the six of Table 1: FULL, CASF-nontrain, CASF-clean, CL3, CL3-ID60, CL3-ID30 |

`<out_dir>/<data>.csv` has one row per readout, split, test set and seed (the columns of
`exps/task1/baselines/<method>.csv` plus `readout`, `layer`, `val_spearman`);
`<data>.json` has mean ± std, the layer picked and the checkpoint; `<data>.config.yaml` the composed
config. Results of the retired `run.py` are `sixset.{csv,json}` with its flat config as `config.yaml`;
`data=sixset` reproduces them and reads the same file.
