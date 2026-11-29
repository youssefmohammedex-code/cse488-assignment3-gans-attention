"""Shape / gradient-flow sanity tests for the GAN.

Run:  python -m pytest tests -q      (or)      python tests/test_gan.py
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gan.models import Discriminator, Generator, weights_init  # noqa: E402


def test_shapes_and_range():
    G, D = Generator(100), Discriminator()
    G.apply(weights_init); D.apply(weights_init)
    x = G(torch.randn(16, 100))
    assert x.shape == (16, 1, 28, 28)
    assert x.min() >= -1 and x.max() <= 1  # Tanh output matches data range
    assert D(x).shape == (16,)


def test_detach_blocks_generator_gradient_in_d_step():
    G, D = Generator(100), Discriminator()
    fake = G(torch.randn(8, 100))
    loss = nn.BCEWithLogitsLoss()(D(fake.detach()), torch.zeros(8))
    loss.backward()
    assert all(p.grad is None for p in G.parameters())
    assert any(p.grad is not None for p in D.parameters())


def test_generator_step_reaches_generator():
    G, D = Generator(100), Discriminator()
    fake = G(torch.randn(8, 100))
    nn.BCEWithLogitsLoss()(D(fake), torch.ones(8)).backward()
    assert all(p.grad is not None for p in G.parameters())


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
