"""Select the optional PyTorch device and seed neural training."""

import random

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

HAVE_TORCH = torch is not None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") if HAVE_TORCH else None


def set_seed(seed: int) -> None:
    """Seeds Python, NumPy and PyTorch random number generators in place."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync() -> None:
    """Waits for queued GPU work so wall-clock timings are accurate."""
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def n_params(model) -> int:
    """Number of trainable and fixed parameters of a module."""
    return int(sum(p.numel() for p in model.parameters()))
