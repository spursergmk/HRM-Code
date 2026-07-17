#!/usr/bin/env python3
"""Fail-fast environment checks for HRM-Code training."""

import json
import sys
from pathlib import Path

import torch

# Allow direct execution as ``python scripts/starcoder_pipeline/check_gpu.py``.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.sdpa_prefixlm import sdpa_varlen_prefixlm


def check_prefixlm_backend() -> None:
    """Exercise the exact packed PrefixLM path used by training."""
    device = "cuda"
    dtype = torch.bfloat16
    # Two packed samples: (prefix=2, response=2) and (prefix=3, response=2),
    # followed by one unused padding slot.
    prefix_lens = torch.tensor([2, 3], dtype=torch.int32)
    causal_lens = torch.tensor([2, 2], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 4, 9], dtype=torch.int32)
    q = torch.randn(10, 2, 64, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(10, 2, 64, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(10, 2, 64, device=device, dtype=dtype, requires_grad=True)

    def run(test_k: torch.Tensor, test_v: torch.Tensor) -> torch.Tensor:
        return sdpa_varlen_prefixlm(
            q, test_k, test_v, False,
            prefix_lens=prefix_lens,
            causal_lens=causal_lens,
            cu_seqlens=cu_seqlens,
            total_seqlen=torch.tensor(9),
            numseqs=torch.tensor(2),
        )

    out = run(k, v)
    if not torch.count_nonzero(out[9]).eq(0):
        raise SystemExit("PrefixLM backend did not zero packed padding")

    # Mutating the second packed sample must not change the first sample.
    isolated_k = k.detach().clone()
    isolated_v = v.detach().clone()
    isolated_k[4:9].normal_(mean=20.0, std=1.0)
    isolated_v[4:9].normal_(mean=20.0, std=1.0)
    isolated_out = run(isolated_k, isolated_v)
    if not torch.equal(out[:4], isolated_out[:4]):
        raise SystemExit("PrefixLM backend leaked attention across packed samples")

    # The first response query (index 2) cannot see the future response token
    # (index 3), while the prefix remains bidirectional within indices 0:2.
    future_k = k.detach().clone()
    future_v = v.detach().clone()
    future_k[3].normal_(mean=30.0, std=1.0)
    future_v[3].normal_(mean=30.0, std=1.0)
    future_out = run(future_k, future_v)
    if not torch.equal(out[2], future_out[2]):
        raise SystemExit("PrefixLM causal response attended to a future token")

    out.float().sum().backward()
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.grad is None or not torch.isfinite(tensor.grad).all():
            raise SystemExit(f"PrefixLM {name} gradient is missing or non-finite")
    print("Packed PrefixLM SDPA isolation/causality/backward: OK")


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    capability = torch.cuda.get_device_capability()
    info = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "capability": capability,
        "bf16": torch.cuda.is_bf16_supported(),
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
    }
    print(json.dumps(info, indent=2))
    if not info["bf16"]:
        raise SystemExit("BF16 is required")
    q = torch.randn(2, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    out.float().sum().backward()
    if not torch.isfinite(out).all() or q.grad is None or not torch.isfinite(q.grad).all():
        raise SystemExit("SDPA BF16 forward/backward produced invalid values")
    print("PyTorch SDPA BF16 forward/backward: OK")
    check_prefixlm_backend()


if __name__ == "__main__":
    main()
