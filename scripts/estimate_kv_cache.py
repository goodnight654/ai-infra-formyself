#!/usr/bin/env python3
"""Estimate decoder-only Transformer KV-cache storage."""

from __future__ import annotations

import argparse


DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1, "int8": 1}


def kv_cache_bytes(
    *, layers: int, tokens: int, kv_heads: int, head_dim: int, batch: int, dtype_bytes: int
) -> int:
    # factor 2 is K plus V. Query heads do not enter the GQA/MQA cache size.
    return 2 * layers * tokens * kv_heads * head_dim * batch * dtype_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--tokens", type=int, required=True, help="prompt + generated tokens per request")
    parser.add_argument("--kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--batch", type=int, default=1, help="simultaneously resident sequences")
    parser.add_argument("--dtype", choices=DTYPE_BYTES, default="bf16")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    args = parser.parse_args()
    if min(args.layers, args.tokens, args.kv_heads, args.head_dim, args.batch, args.tensor_parallel_size) < 1:
        parser.error("all dimensions must be positive")
    total = kv_cache_bytes(
        layers=args.layers,
        tokens=args.tokens,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        batch=args.batch,
        dtype_bytes=DTYPE_BYTES[args.dtype],
    )
    print(f"logical KV cache: {total:,} bytes = {total / 2**30:.3f} GiB")
    print(f"ideal TP-local share: {total / args.tensor_parallel_size / 2**30:.3f} GiB per GPU")
    print("Add allocator block rounding, model weights, CUDA graphs, activations, and runtime workspace.")


if __name__ == "__main__":
    main()
