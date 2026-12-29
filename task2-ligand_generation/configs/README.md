# Downstream (generator) configs

Hydra configs for the VoxBind generator: `task2-ligand_generation/train_ddp.py` (training) and
`task2-ligand_generation/sample.py` (sampling). Encoder pretraining has its own tree in `pretrain/configs/`.

Run from the repository root in the `voxbind` environment.

```bash
python script/generation.py preset --gpus 4,5,6,7 voxbind_fusion_champion_reference exp_name=reference
python script/generation.py train --mode fusion --gpus 4,5,6,7 --encoder model/CDG_v2/checkpoint_e0025.pth.tar
```

Presets resolve Hydra overrides relative to `task2-ligand_generation/`. Set
`dset.crops_dir`, `model.density_pretrained_path` and `pretrained_path` to local
paths as needed. The `train` and `sample` commands resolve path arguments from
the current directory. Add `--dry-run` before the preset name to check composition.

## Layout

| Path | What it is |
| --- | --- |
| `config_train.yaml` | Base training config. |
| `config_sample.yaml`, `config_sample_from_file.yaml` | Sampling configs. |
| `experiment/*.yaml` | Named presets composed on `config_train.yaml`. |
| `dset/`, `model/`, `vox/`, `wjs/` | The reusable axes. `wjs/` holds the walk-jump sampler settings. |

`dset/crossdocked.yaml`, `dset/crossdocked_xray.yaml`, `vox/` and `hydra/` also exist in
`pretrain/configs/`, because each tree is self-contained. Keep the two copies in step.

## Presets

All five are generator trainings on CrossDocked with X-ray density crops, at batch 32 per rank.

| Preset | What it trains |
| --- | --- |
| `voxbind_fusion_champion_reference` | Frozen 100M champion encoder (`model/champion_100m_v2_mask075`, epoch 49), `proj_sum` fusion. The encoder also sees the reference ligand's atom channels (`density_encoder_sees_ligand`). Warm-starts from the vanilla σ=0.9 denoiser. |
| `voxbind_frozenenc_channelvit_atomblob7_v2p1` | Frozen atomblob7 v2.1 ChannelViT encoder (groups `[7,4,1,1]`), `proj_sum` fusion, ligand atom channels zeroed in the encoder input. |
| `voxbind_frozenenc_channelvit_atomblob7_v2p1_ligmask` | Same, with density and gradient magnitude also blanked inside the ligand footprint (`density_mask_ligand`), which removes the ligand's own density. |
| `voxbind_frozenenc_channelvit_atomblob7_v2p1_v3` | Same as `_ligmask` with `encoder_replace` fusion. |
| `voxbind_frozenenc_plinder` | Frozen 260616 PLINDER ViT-MAE encoder (fused patch embedding), `proj_sum` fusion. |

## `model.fusion`

Use the names below for training. Sampling also reads earlier names from saved checkpoints.

| Option | Mechanism | Saved checkpoint name |
| --- | --- | --- |
| `proj_sum` | Zero-init projection of `[x, density]` added to the ligand+pocket sum. The production recipe: inert at step 0, and the correction can depend on the noisy generation target. | `default` |
| `proj_pocket` | The same projection, fused into the pocket representation alone, so it never sees ligand features. | `protein_first` |
| `token_concat` | Each voxel is concatenated with its own patch's encoder token, i.e. fusion before unpatchify, at full resolution. | `v4` |
| `encoder_replace` | The frozen encoder replaces the pocket encoder entirely and fuses into the ligand features through a normal-init projection. The one mode that is active at step 0; it overfit and was dropped. | `v3` |
| `cross_attn` | The U-Net's attention levels cross-attend to the encoder's tokens. | — |

The authoritative list is `FUSION_MODES` in `voxbind/models/voxbind.py`. An unknown value raises
rather than falling back, so a typo cannot quietly train the wrong experiment.
