"""A tiny sequence-reversal task used to show that the attention module learns
interpretable patterns: to output token ``x[T-1-i]`` at position ``i`` the model
must attend from query position i to key position T-1-i (an anti-diagonal).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .multi_head import MultiHeadAttention


class ReversalModel(nn.Module):
    def __init__(self, vocab: int = 10, seq_len: int = 10, d_model: int = 64, num_heads: int = 4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        pos = torch.arange(x.size(1), device=x.device)
        h = self.tok(x) + self.pos(pos)
        a, w = self.attn(h, mask=mask)
        return self.head(self.norm(h + a)), w


def make_batch(batch: int, seq_len: int, vocab: int, gen: torch.Generator | None = None):
    x = torch.randint(0, vocab, (batch, seq_len), generator=gen)
    return x, x.flip(1)


def train_reversal(steps: int = 400, seq_len: int = 10, vocab: int = 10, d_model: int = 64,
                   num_heads: int = 4, lr: float = 3e-3, seed: int = 0, mask: torch.Tensor | None = None,
                   verbose: bool = True):
    """Train on random sequences. Returns (model, losses, per_position_accuracy).

    Passing a causal ``mask`` makes the task partly impossible: position i can
    only see keys <= i, so the first half (whose targets lie in the future)
    cannot be solved - a direct demonstration of what masking removes.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = ReversalModel(vocab, seq_len, d_model, num_heads)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    for step in range(1, steps + 1):
        x, y = make_batch(128, seq_len, vocab, gen)
        logits, _ = model(x, mask=mask)
        loss = loss_fn(logits.reshape(-1, vocab), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if verbose and step % 100 == 0:
            print(f"step {step:5d}  loss {loss.item():.4f}")
    model.eval()
    with torch.no_grad():
        x, y = make_batch(2000, seq_len, vocab, gen)
        acc = (model(x, mask=mask)[0].argmax(-1) == y).float().mean(0)  # (seq_len,)
    return model, losses, acc
