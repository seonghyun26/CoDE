# Model checkpoints

The [CoDE model repository](https://huggingface.co/hyunnnnnnnn/CoDE) is reserved for the pretrained weights. The weights and a pinned release revision are pending.

For fusion training, place the matching files together under `model/CDG_v2/`:

- `checkpoint_e0025.pth.tar`
- `cfg.yaml`

To use a local encoder elsewhere, pass its checkpoint path with `--encoder` and keep its configuration in the same directory. The affinity pretraining preset produces a different encoder. Base training runs independently with `python script/generation.py train --mode base --gpus 0`.

Training writes checkpoints under `exps/`. Git ignores local weights.
