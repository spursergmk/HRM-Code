"""Pure PyTorch SDPA backends for packed PrefixLM training and KV-cache inference."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def compute_aux_seq_tensors_scalars(
    prefix_lens: np.ndarray,
    causal_lens: np.ndarray,
    batch_max_tokens: int,
):
    """Build the fixed-shape packing metadata consumed by the model."""
    total_lens = prefix_lens + causal_lens
    tensors = {
        "prefix_lens": np.pad(prefix_lens, (0, batch_max_tokens - prefix_lens.shape[0])),
        "causal_lens": np.pad(causal_lens, (0, batch_max_tokens - causal_lens.shape[0])),
        "cu_seqlens": np.pad(
            np.cumsum(total_lens, dtype=np.int32),
            (1, batch_max_tokens - total_lens.shape[0] - 1),
        ),
    }
    scalars = {
        "total_seqlen": int(total_lens.sum()),
        "numseqs": total_lens.shape[0],
        "max_seqlen_prefix": int(prefix_lens.max()),
        "max_seqlen_causal": int(causal_lens.max()),
        "max_seqlen_all": int(total_lens.max()),
    }
    return tensors, scalars


def _as_int(value: Any) -> int:
    if isinstance(value, Tensor):
        return int(value.item())
    return int(value)


def _heads_first(x: Tensor) -> Tensor:
    # [..., sequence, heads, head_dim] -> [..., heads, sequence, head_dim]
    return x.transpose(-3, -2)


def _sequence_first(x: Tensor) -> Tensor:
    return x.transpose(-3, -2)


def sdpa_varlen_prefixlm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    is_causal: bool,
    prefix_lens: Tensor,
    causal_lens: Tensor,
    cu_seqlens: Tensor,
    total_seqlen: Tensor,
    numseqs: Tensor,
    max_seqlen_prefix: Tensor | None = None,
    max_seqlen_causal: Tensor | None = None,
    max_seqlen_all: Tensor | None = None,
) -> Tensor:
    """Apply PrefixLM attention independently to every packed sequence.

    Prefix queries attend only to their own prefix (bidirectionally for a
    PrefixLM). Response queries attend to their prefix and earlier response
    tokens. Padding remains zero and cannot participate in attention.
    """
    del max_seqlen_prefix, max_seqlen_causal, max_seqlen_all
    output = torch.zeros_like(q)
    sequence_count = _as_int(numseqs)

    for sequence_index in range(sequence_count):
        start = _as_int(cu_seqlens[sequence_index])
        prefix_length = _as_int(prefix_lens[sequence_index])
        causal_length = _as_int(causal_lens[sequence_index])
        end = start + prefix_length + causal_length

        if prefix_length:
            prefix_q = _heads_first(q[start:start + prefix_length])
            prefix_k = _heads_first(k[start:start + prefix_length])
            prefix_v = _heads_first(v[start:start + prefix_length])
            prefix_output = F.scaled_dot_product_attention(
                prefix_q,
                prefix_k,
                prefix_v,
                dropout_p=0.0,
                is_causal=is_causal,
            )
            output[start:start + prefix_length] = _sequence_first(prefix_output)

        if causal_length:
            response_q = _heads_first(q[start + prefix_length:end])
            all_k = _heads_first(k[start:end])
            all_v = _heads_first(v[start:end])
            query_positions = torch.arange(causal_length, device=q.device).unsqueeze(1)
            key_positions = torch.arange(prefix_length + causal_length, device=q.device).unsqueeze(0)
            # Boolean SDPA masks use True for positions that are allowed.
            attention_mask = key_positions <= (prefix_length + query_positions)
            response_output = F.scaled_dot_product_attention(
                response_q,
                all_k,
                all_v,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            )
            output[start + prefix_length:end] = _sequence_first(response_output)

    # output was zero-initialized, so unused packed-token capacity is already zero.
    if _as_int(total_seqlen) > q.shape[0]:
        raise ValueError("total_seqlen exceeds the packed token buffer")
    return output


def sdpa_with_kvcache(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    cache_seqlens: Tensor | int,
    causal: bool,
) -> Tensor:
    """Update a static KV cache and attend with PyTorch SDPA.

    This path is used only under inference mode. The explicit per-batch loop
    keeps cache indexing simple and correct for independently sized prompts.
    """
    if q.ndim != 4:
        raise ValueError(f"KV-cache attention expects [batch, seq, heads, dim], got {q.shape}")
    batch_size, query_length = q.shape[:2]
    if isinstance(cache_seqlens, Tensor):
        lengths = cache_seqlens.reshape(-1)
        if lengths.numel() == 1:
            lengths = lengths.expand(batch_size)
    else:
        lengths = torch.full((batch_size,), int(cache_seqlens), device=q.device, dtype=torch.int64)

    outputs = []
    for batch_index in range(batch_size):
        cache_start = _as_int(lengths[batch_index])
        cache_end = cache_start + k.shape[1]
        if cache_end > k_cache.shape[1]:
            raise ValueError(f"KV cache overflow: need {cache_end}, capacity {k_cache.shape[1]}")
        with torch.no_grad():
            k_cache[batch_index, cache_start:cache_end].copy_(k[batch_index])
            v_cache[batch_index, cache_start:cache_end].copy_(v[batch_index])

        query = _heads_first(q[batch_index])
        keys = _heads_first(k_cache[batch_index, :cache_end])
        values = _heads_first(v_cache[batch_index, :cache_end])
        mask = None
        if causal and query_length > 1:
            query_positions = cache_start + torch.arange(query_length, device=q.device).unsqueeze(1)
            key_positions = torch.arange(cache_end, device=q.device).unsqueeze(0)
            mask = key_positions <= query_positions
        attended = F.scaled_dot_product_attention(
            query,
            keys,
            values,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False,
        )
        outputs.append(_sequence_first(attended))
    return torch.stack(outputs, dim=0)
