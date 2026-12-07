"""Shared paths and reproducibility settings."""

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT.parent / "Data" / "Dataset - Yamaha-CMU Off-Road Dataset" / "yamaha_v0"
CACHE_DIR = Path(os.environ.get("ME52042_CACHE", r"C:\ml\me52042\cache")).resolve()
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
SPLITS_DIR = ROOT / "splits"
SEED = 42
HALF_SIZE = (512, 272)  # OpenCV uses (width, height).


def set_seed(seed=SEED):
    """Seed Python, NumPy and PyTorch, including CUDA generators."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def ensure_output_dirs():
    """Create the small output directories in the repository."""
    for directory in (FIGURES_DIR, RESULTS_DIR, SPLITS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
