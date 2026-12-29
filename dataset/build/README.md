# Data preparation

Run the following from the project root in the voxbind environment. Data stays under `dataset/data/`. Use a dry run first to inspect the plan without downloading or processing anything.

```bash
python -m dataset.build --dry-run
python -m dataset.build all
```

The default command skips downloads and processing for completed tasks. It checks PLINDER manifests and archives, PDBbind inventories and CrossDocked split membership and crop files. A dry run only previews reuse and omits expensive archive checks. Use an explicit stage to prepare raw inputs independently.

Select one task or several by name.

```bash
python -m dataset.build pretrain
python -m dataset.build task1
python -m dataset.build task2
python -m dataset.build task1 task2
```

Use `--stage download` to prepare the inputs and fetch density maps. This includes indexing PDBbind and building CrossDocked tuples because the map downloaders need those IDs. Use `--stage process` on prepared inputs for crops, boxes and voxels.

| Selection | Input preparation | Processing |
|---|---|---|
| pretrain | Frozen PLINDER v2 selection, mmCIF and CCP4 maps | Build tuples and density boxes, then apply the paper's frozen PDB exclusions. |
| task1 | Pinned PDBbind refined archive and LP labels, general structures from the v2019 mirror, PDBe maps | Build atom voxels, ligand vdW channels, normalized density and gradients. |
| task2 | CrossDocked pocket archive and verified split, train/test tuples, PDBe maps and structures | Align each pocket and build normalized v5 crops. |

The registry dispatches the individual modules under `plinder/`, `pdbbind/` and `crossdocked/`. Run individual modules for specialized options, including `00b_density_preprocess.py --mode resample` and `dataset/build/density_audit.py --dataset pdbbind`. External evaluation sets under `external/` are separate. The CrossDocked archive uses Google Drive and requires `gdown`. Existing frozen selections and complete pretraining outputs are reused. The PLINDER density box alone takes about 164 GiB. Allow additional space for inputs and intermediate files. The final dataset can exceed 700 GiB.

## Integrity and recovery

A new PDBbind voxel build records its recipe before writing arrays. Rerun the same command after interruption to reuse valid arrays. For older partial voxel directories without `metadata.json`, run the affected `voxelize` command printed by `python -m dataset.build task1 --stage process --dry-run` with `--overwrite` appended, then rerun the pipeline. This rebuilds the arrays because their original settings cannot be verified.

Rerun the same command after interruption. PLINDER restarts the unfinished step and reuses completed steps. A failed map, nonfinite value or constant encoded box stops publication. The builder checks 112,733 source rows and 107,516 retained rows. Reuse scans every box for constant rows, including zero-filled rows, even when a validation count is present. New boxes also carry a SHA-256 digest, checked during that scan. Invalid manifests are rebuilt unless existing density boxes depend on the source row order.

The Task 2 download stage installs the 100 full receptors at `dataset/data/crossdocked/test_set/` for Vina. It verifies the [pinned test_set.zip mirror](https://huggingface.co/datasets/GlowBond/CrossDocked2020/blob/c99545bed65719f1e752e7cfa419b771a224a015/test_set.zip) and the extracted receptor inventory. To use a local copy, place the archive at `dataset/data/crossdocked/test_set.zip` before running the build. A valid existing directory is reused without a download.

CrossDocked checks the pinned split digest and the presence of all referenced pocket and ligand files. It verifies tuple IDs and order before reuse, including with `--stage process`. The published split excludes 19 empty training pockets, leaving 99,981 training pairs and 100 test pairs. Mismatched tuples are rejected without overwriting them. Keep `split_by_name.pt` in `dataset/data/` or run the download stage first.
