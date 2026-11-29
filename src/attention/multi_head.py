"""Multi-head attention built on top of :func:`scaled_dot_product_attention`."""
from __future__ import annotations

import torch
import torch.nn as nn

from .scaled_dot_product import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    """MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W_O,
    head_i = Attention(Q W_Q^i, K W_K^i, V W_V^i).

    All h heads are computed in parallel: one (d_model x d_model) projection
    produces every head's slice, which is then reshaped to
    ``(B, h, T, d_k)`` so a single batched matmul handles all heads.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.dropout = dropout

        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)

        self.last_attn: torch.Tensor | None = None  # cached for visualisation
        self._reset_parameters()

    def _reset_parameters(self):
        for lin in (self.w_q, self.w_k, self.w_v, self.w_o):
            nn.init.xavier_uniform_(lin.weight)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, d_model) -> (B, h, T, d_k)
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, h, T, d_k) -> (B, T, d_model)
        b, _, t, _ = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: ``(B, T_q, d_model)``
            key/value: ``(B, T_k, d_model)``; default to ``query`` (self-attention).
            mask: boolean, broadcastable to ``(B, h, T_q, T_k)``. Typical shapes:
                padding ``(B, 1, 1, T_k)``, causal ``(1, 1, T_q, T_k)``, or a
                per-head ``(B, h, T_q, T_k)``. A 2-D ``(T_q, T_k)`` or 3-D
                ``(B, T_q, T_k)`` mask is also accepted and expanded.

        Returns:
            output ``(B, T_q, d_model)`` and weights ``(B, h, T_q, T_k)``.
        """
        key = query if key is None else key
        value = key if value is None else value

        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        if mask is not None:
            if mask.dim() == 2:      # (T_q, T_k)
                mask = mask.view(1, 1, *mask.shape)
            elif mask.dim() == 3:    # (B, T_q, T_k) -> same mask for all heads
                mask = mask.unsqueeze(1)

        out, attn = scaled_dot_product_attention(
            q, k, v, mask=mask, dropout_p=self.dropout, training=self.training
        )
        self.last_attn = attn.detach()
        return self.w_o(self._merge_heads(out)), attn
