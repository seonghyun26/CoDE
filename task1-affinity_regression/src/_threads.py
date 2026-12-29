"""CPU thread cap for the modules that load numpy and torch.

The probe is a tiny MLP head plus voxel assembly on the CPU; torch and numpy default to every core,
which pushed the load past 100 with several probes in parallel. The environment must be set before
numpy and torch are imported, so every torch module of this package imports this one first; an
explicit higher setting (main.py's evaluate stage sets OMP_NUM_THREADS=4) is respected.
torch.set_num_threads covers a process that imported torch before this module.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
