"""Shared helpers: seeding, device selection, image grids."""
from __future__ import annotations

import random

import numpy as np
import torch
from torchvision.utils import make_grid


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_grid(images: torch.Tensor, nrow: int = 8) -> np.ndarray:
    """``(N, C, H, W)`` in [-1, 1] -> HxWx3 numpy array in [0, 1] for imshow."""
    grid = make_grid(images.detach().cpu(), nrow=nrow, normalize=True, value_range=(-1, 1), pad_value=1.0)
    return grid.permute(1, 2, 0).numpy()
