"""MNIST / Fashion-MNIST loading, normalised to [-1, 1]."""
from __future__ import annotations

import torch
from torchvision import datasets

_DATASETS = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}

FASHION_CLASSES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_tensors(name: str = "mnist", root: str = "data", train: bool = True):
    """Return images ``(N, 1, 28, 28)`` in [-1, 1] and labels ``(N,)``.

    The whole dataset (~47 MB as float32) is held in memory: this is far
    faster than a per-sample PIL ``transforms`` pipeline, which matters when
    training on CPU.
    """
    if name not in _DATASETS:
        raise ValueError(f"dataset must be one of {list(_DATASETS)}")
    ds = _DATASETS[name](root=root, train=train, download=True)
    x = ds.data.float().div_(127.5).sub_(1.0).unsqueeze(1)  # uint8 [0,255] -> [-1,1]
    return x, ds.targets.clone()


class TensorBatchLoader:
    """Minimal in-memory loader: shuffles indices once per epoch and slices whole
    batches. Same semantics as ``DataLoader(shuffle=True, drop_last=True)`` but
    avoids per-sample indexing + collation, which dominates on CPU."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch_size: int,
                 shuffle: bool = True, seed: int | None = None):
        self.x, self.y, self.batch_size, self.shuffle = x, y, batch_size, shuffle
        self.gen = torch.Generator().manual_seed(seed) if seed is not None else None

    def __len__(self) -> int:
        return len(self.x) // self.batch_size

    def __iter__(self):
        n = len(self) * self.batch_size
        idx = torch.randperm(len(self.x), generator=self.gen) if self.shuffle else torch.arange(len(self.x))
        for i in range(0, n, self.batch_size):
            j = idx[i:i + self.batch_size]
            yield self.x[j], self.y[j]


def get_dataloader(name: str = "mnist", batch_size: int = 128, root: str = "data",
                   train: bool = True, shuffle: bool = True, seed: int | None = None) -> TensorBatchLoader:
    x, y = load_tensors(name, root, train)
    return TensorBatchLoader(x, y, batch_size, shuffle, seed)
