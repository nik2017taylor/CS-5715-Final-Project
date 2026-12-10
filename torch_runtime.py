"""Select the optional PyTorch device and seed neural training."""

import random

import numpy as np


try:
    import torch
except ImportError:
    torch = None

HAVE_TORCH = torch is not None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") if HAVE_TORCH else None


def set_seed(seed):
    """Seeds Python, NumPy, and PyTorch random number generators in place.

    Args:
        seed: Seed used to initialize random generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
