"""Dual-phase adversarial training loop with BCE loss.

Per mini-batch:
  Phase 1 (Discriminator):  max_D  E[log D(x)] + E[log(1 - D(G(z)))]
      L_D = BCE(D(x), 1) + BCE(D(G(z).detach()), 0)
  Phase 2 (Generator, non-saturating):  max_G  E[log D(G(z))]
      L_G = BCE(D(G(z)), 1)

Usage:
    python -m src.gan.train --dataset mnist --epochs 50
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from matplotlib.figure import Figure

from ..utils import get_device, set_seed, to_grid
from .data import get_dataloader
from .models import Discriminator, Generator, weights_init


@dataclass
class GANConfig:
    dataset: str = "mnist"           # "mnist" | "fashion"
    epochs: int = 50
    batch_size: int = 128
    latent_dim: int = 100
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    betas: tuple[float, float] = (0.5, 0.999)
    real_label: float = 0.9          # one-sided label smoothing (1.0 disables)
    d_dropout: float = 0.3
    seed: int = 42
    n_fixed: int = 64                # size of the fixed-noise sample grid
    snapshot_epochs: list[int] = field(default_factory=lambda: [1, 2, 5, 10, 20, 30, 50, 75, 100])
    data_root: str = "data"
    out_dir: str = "outputs"


def train_gan(cfg: GANConfig, verbose: bool = True) -> dict:
    """Train a vanilla GAN. Returns a dict with models, history and snapshots,
    and writes checkpoints / history / sample grids to ``cfg.out_dir``."""
    set_seed(cfg.seed)
    device = get_device()
    if device.type == "cpu":
        # Small MLPs scale poorly past ~8 threads; oversubscription slows them down.
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    out = Path(cfg.out_dir) / cfg.dataset
    out.mkdir(parents=True, exist_ok=True)

    loader = get_dataloader(cfg.dataset, cfg.batch_size, cfg.data_root, seed=cfg.seed)

    G = Generator(cfg.latent_dim).to(device)
    D = Discriminator(dropout=cfg.d_dropout).to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    criterion = nn.BCEWithLogitsLoss()
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg.lr_g, betas=cfg.betas)
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg.lr_d, betas=cfg.betas)

    fixed_z = torch.randn(cfg.n_fixed, cfg.latent_dim, device=device)
    history = {k: [] for k in ("loss_d", "loss_g", "d_real", "d_fake")}
    snapshots: dict[int, torch.Tensor] = {}

    for epoch in range(1, cfg.epochs + 1):
        G.train(); D.train()
        sums = dict.fromkeys(history, 0.0)
        t0 = time.time()
        for real, _ in loader:
            real = real.to(device)
            b = real.size(0)
            ones = torch.full((b,), cfg.real_label, device=device)
            zeros = torch.zeros(b, device=device)

            # ---------------- Phase 1: update D ----------------
            z = torch.randn(b, cfg.latent_dim, device=device)
            fake = G(z)
            logits_real = D(real)
            logits_fake = D(fake.detach())          # detach: no gradient into G here
            loss_d = criterion(logits_real, ones) + criterion(logits_fake, zeros)
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # ---------------- Phase 2: update G ----------------
            # Re-score the same fakes with the *updated* D; target = "real" (1).
            logits_fake_g = D(fake)
            loss_g = criterion(logits_fake_g, torch.ones(b, device=device))
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

            sums["loss_d"] += loss_d.item()
            sums["loss_g"] += loss_g.item()
            sums["d_real"] += torch.sigmoid(logits_real).mean().item()
            sums["d_fake"] += torch.sigmoid(logits_fake).mean().item()

        n = len(loader)
        for k in history:
            history[k].append(sums[k] / n)

        if epoch in cfg.snapshot_epochs or epoch == cfg.epochs:
            G.eval()
            with torch.no_grad():
                snapshots[epoch] = G(fixed_z).cpu()
            _save_grid(snapshots[epoch], out / f"samples_epoch_{epoch:03d}.png", f"Epoch {epoch}")

        if verbose:
            print(f"[{cfg.dataset}] epoch {epoch:3d}/{cfg.epochs}  "
                  f"L_D={history['loss_d'][-1]:.3f}  L_G={history['loss_g'][-1]:.3f}  "
                  f"D(x)={history['d_real'][-1]:.3f}  D(G(z))={history['d_fake'][-1]:.3f}  "
                  f"({time.time() - t0:.1f}s)", flush=True)

    torch.save({"G": G.state_dict(), "D": D.state_dict(), "config": asdict(cfg),
                "fixed_z": fixed_z.cpu(), "snapshots": snapshots}, out / "checkpoint.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))
    return {"G": G, "D": D, "history": history, "snapshots": snapshots,
            "fixed_z": fixed_z, "config": cfg}


def load_checkpoint(path: str | Path, device=None) -> dict:
    """Rebuild G and D from ``checkpoint.pt`` (no retraining needed)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = GANConfig(**ckpt["config"])
    G = Generator(cfg.latent_dim).to(device)
    D = Discriminator(dropout=cfg.d_dropout).to(device)
    G.load_state_dict(ckpt["G"]); D.load_state_dict(ckpt["D"])
    G.eval(); D.eval()
    hist_path = Path(path).with_name("history.json")
    history = json.loads(hist_path.read_text()) if hist_path.exists() else None
    return {"G": G, "D": D, "config": cfg, "history": history,
            "fixed_z": ckpt["fixed_z"].to(device), "snapshots": ckpt["snapshots"]}


def _save_grid(images: torch.Tensor, path: Path, title: str) -> None:
    # Object-oriented API (no pyplot) so this never disturbs a notebook's backend.
    fig = Figure(figsize=(5, 5))
    ax = fig.subplots()
    ax.imshow(to_grid(images, nrow=8)); ax.set_title(title); ax.axis("off")
    fig.savefig(path, bbox_inches="tight", dpi=120)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--real-label", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="outputs")
    a = p.parse_args()
    cfg = GANConfig(dataset=a.dataset, epochs=a.epochs, batch_size=a.batch_size, lr_g=a.lr, lr_d=a.lr,
                    real_label=a.real_label, seed=a.seed, out_dir=a.out_dir)
    train_gan(cfg)


if __name__ == "__main__":
    main()
