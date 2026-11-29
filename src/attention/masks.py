"""Attention mask helpers.

Convention used throughout this package: a mask is a boolean tensor where
``True`` means "this query may attend to this key" and ``False`` means
"blocked". Masks are shaped so that they broadcast against attention scores of
shape ``(batch, heads, T_q, T_k)``.
"""
from __future__ import annotations

import torch


def causal_mask(t_q: int, t_k: int | None = None, device=None) -> torch.Tensor:
    """Lower-triangular mask so position i only sees keys j <= i.

    Returns shape ``(1, 1, T_q, T_k)`` -> broadcasts over batch and heads.
    """
    t_k = t_q if t_k is None else t_k
    m = torch.ones(t_q, t_k, dtype=torch.bool, device=device).tril()
    return m.view(1, 1, t_q, t_k)


def padding_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """Mask out padded *key* positions.

    Args:
        lengths: ``(B,)`` true (unpadded) length of each sequence.
        max_len: padded length ``T_k`` (defaults to ``lengths.max()``).

    Returns shape ``(B, 1, 1, T_k)`` -> broadcasts over heads and queries.
    """
    max_len = int(lengths.max()) if max_len is None else max_len
    idx = torch.arange(max_len, device=lengths.device)
    m = idx.unsqueeze(0) < lengths.unsqueeze(1)  # (B, T_k)
    return m.view(-1, 1, 1, max_len)


def combine_masks(*masks: torch.Tensor | None) -> torch.Tensor | None:
    """Logical AND of any number of broadcastable boolean masks (None ignored)."""
    out = None
    for m in masks:
        if m is None:
            continue
        out = m if out is None else (out & m)
    return out
