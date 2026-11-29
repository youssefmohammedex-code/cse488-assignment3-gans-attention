"""Scaled dot-product attention (Vaswani et al., 2017).

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    scale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention.

    Args:
        q: queries ``(..., T_q, d_k)``
        k: keys    ``(..., T_k, d_k)``
        v: values  ``(..., T_k, d_v)``
        mask: optional boolean tensor broadcastable to ``(..., T_q, T_k)``;
            ``True`` = keep, ``False`` = block.
        dropout_p: dropout applied to the attention weights (training only).
        training: whether dropout is active.
        scale: divide scores by sqrt(d_k). Exposed only so the effect of the
            scaling can be studied; leave ``True`` in practice.

    Returns:
        output ``(..., T_q, d_v)`` and attention weights ``(..., T_q, T_k)``.
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1)  # (..., T_q, T_k)
    if scale:
        scores = scores / math.sqrt(d_k)

    if mask is not None:
        # Adding -inf before the softmax gives exactly zero probability.
        scores = scores.masked_fill(~mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)

    if mask is not None:
        # A query whose keys are *all* masked yields softmax over all -inf = NaN.
        # Define its output as zero instead of propagating NaNs.
        weights = torch.nan_to_num(weights, nan=0.0)

    if dropout_p > 0.0 and training:
        weights = F.dropout(weights, p=dropout_p)

    return weights @ v, weights
