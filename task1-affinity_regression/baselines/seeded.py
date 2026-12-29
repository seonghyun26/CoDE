"""Run a native trainer that exposes its seed list as a module constant."""

import importlib
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    trainer = importlib.import_module(sys.argv.pop(1))
    trainer.SEEDS = [int(seed) for seed in os.environ["SEEDS"].split()]
    trainer.main()
