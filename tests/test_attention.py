"""Correctness tests for the attention package.

Run:  python -m pytest tests -q      (or)      python tests/test_attention.py
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.attention import (MultiHeadAttention, causal_mask, combine_masks,  # noqa: E402
                           padding_mask, scaled_dot_product_attention)

torch.manual_seed(0)
ATOL = 1e-5


def test_sdpa_matches_pytorch():
    q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
    ours, w = scaled_dot_product_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(ours, ref, atol=ATOL)
    assert torch.allclose(w.sum(-1), torch.ones(2, 3, 5), atol=ATOL)  # rows are distributions


def test_sdpa_manual_formula():
    q, k, v = torch.randn(4, 6), torch.randn(7, 6), torch.randn(7, 3)
    expected = torch.softmax(q @ k.T / math.sqrt(6), dim=-1) @ v
    ours, _ = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(ours, expected, atol=ATOL)


def test_sdpa_mask_matches_pytorch():
    q, k, v = (torch.randn(2, 4, 6, 8) for _ in range(3))
    m = causal_mask(6)
    ours, w = scaled_dot_product_attention(q, k, v, mask=m)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    assert torch.allclose(ours, ref, atol=ATOL)
    assert torch.all(w[..., ~m[0, 0]] == 0)  # masked positions get exactly zero weight


def test_fully_masked_row_is_zero_not_nan():
    q, k, v = (torch.randn(1, 3, 4) for _ in range(3))
    m = torch.ones(1, 3, 3, dtype=torch.bool)
    m[0, 1] = False
    out, w = scaled_dot_product_attention(q, k, v, mask=m)
    assert not torch.isnan(out).any()
    assert torch.all(out[0, 1] == 0) and torch.all(w[0, 1] == 0)


def test_mask_shapes_and_combination():
    pm = padding_mask(torch.tensor([3, 5]), 5)
    cm = causal_mask(5)
    assert pm.shape == (2, 1, 1, 5) and cm.shape == (1, 1, 5, 5)
    both = combine_masks(pm, cm)
    assert both.shape == (2, 1, 5, 5)
    assert both[0, 0, 4].tolist() == [True, True, True, False, False]  # padded keys 3,4 blocked
    assert both[1, 0, 1].tolist() == [True, True, False, False, False]  # future keys blocked


def _copy_to_torch_mha(ours: MultiHeadAttention) -> nn.MultiheadAttention:
    ref = nn.MultiheadAttention(ours.d_model, ours.num_heads, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]))
        ref.in_proj_bias.copy_(torch.cat([ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]))
        ref.out_proj.weight.copy_(ours.w_o.weight)
        ref.out_proj.bias.copy_(ours.w_o.bias)
    return ref.eval()


def test_mha_matches_pytorch():
    mha = MultiHeadAttention(32, 4).eval()
    ref = _copy_to_torch_mha(mha)
    x = torch.randn(3, 7, 32)
    ours, w = mha(x)
    theirs, w_ref = ref(x, x, x, need_weights=True, average_attn_weights=False)
    assert torch.allclose(ours, theirs, atol=ATOL)
    assert torch.allclose(w, w_ref, atol=ATOL)


def test_mha_causal_and_padding_match_pytorch():
    mha = MultiHeadAttention(32, 4).eval()
    ref = _copy_to_torch_mha(mha)
    x = torch.randn(2, 6, 32)
    lengths = torch.tensor([6, 4])
    mask = combine_masks(padding_mask(lengths, 6), causal_mask(6))
    ours, _ = mha(x, mask=mask)
    # PyTorch convention is inverted: True = *blocked*.
    theirs, _ = ref(x, x, x, attn_mask=~causal_mask(6)[0, 0],
                    key_padding_mask=~padding_mask(lengths, 6)[:, 0, 0])
    assert torch.allclose(ours, theirs, atol=ATOL)


def test_causal_mask_blocks_future_information():
    mha = MultiHeadAttention(16, 2).eval()
    x = torch.randn(1, 8, 16)
    y1, _ = mha(x, mask=causal_mask(8))
    x2 = x.clone()
    x2[:, 5:] += torch.randn(1, 3, 16) * 10  # perturb future tokens 5..7
    y2, _ = mha(x2, mask=causal_mask(8))
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=ATOL)  # positions 0..4 unaffected
    assert not torch.allclose(y1[:, 5:], y2[:, 5:], atol=ATOL)


def test_cross_attention_shapes():
    mha = MultiHeadAttention(24, 3)
    q, kv = torch.randn(2, 5, 24), torch.randn(2, 9, 24)
    out, w = mha(q, kv, kv)
    assert out.shape == (2, 5, 24) and w.shape == (2, 3, 5, 9)


def test_parameter_count():
    d = 64
    mha = MultiHeadAttention(d, 8)
    assert sum(p.numel() for p in mha.parameters()) == 4 * d * d + 4 * d


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
