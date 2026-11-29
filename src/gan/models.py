"""Vanilla (fully-connected) GAN for 28x28 grayscale images."""
from __future__ import annotations

import torch
import torch.nn as nn

IMG_SHAPE = (1, 28, 28)
IMG_DIM = 28 * 28


class Generator(nn.Module):
    """z ~ N(0, I) in R^latent_dim  ->  image in [-1, 1]^(1x28x28).

    LeakyReLU keeps gradients alive for negative pre-activations, BatchNorm
    stabilises the scale of hidden activations, and Tanh matches the [-1, 1]
    normalisation of the real data.
    """

    def __init__(self, latent_dim: int = 100, hidden: tuple[int, ...] = (256, 512, 1024)):
        super().__init__()
        self.latent_dim = latent_dim
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for i, h in enumerate(hidden):
            layers.append(nn.Linear(in_dim, h))
            if i > 0:  # no BN directly on the noise projection
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_dim = h
        layers += [nn.Linear(in_dim, IMG_DIM), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).view(-1, *IMG_SHAPE)


class Discriminator(nn.Module):
    """image -> a single *logit* (no sigmoid).

    The sigmoid is folded into ``nn.BCEWithLogitsLoss`` which uses the
    log-sum-exp trick and is numerically safer than Sigmoid + BCELoss.
    Dropout keeps D from memorising the training set and overpowering G.
    """

    def __init__(self, hidden: tuple[int, ...] = (512, 256), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = IMG_DIM
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.LeakyReLU(0.2, inplace=True), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1)).squeeze(1)


def weights_init(m: nn.Module) -> None:
    """N(0, 0.02) init as recommended by Radford et al. (DCGAN)."""
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
