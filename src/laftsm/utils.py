"""Shared utilities for the SQLi detection pipeline."""

import os
import random

import numpy as np


def set_seeds(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch (if available)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            # Force cuDNN to use deterministic algorithms.
            # Without these two lines cuDNN selects the fastest (non-deterministic)
            # kernel each run, causing different results even with identical seeds.
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


