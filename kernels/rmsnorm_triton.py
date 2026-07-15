"""A row-wise Triton RMSNorm kernel with a PyTorch fallback reference."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # lets CPU-only environments import the reference function
    triton = None
    tl = None


def rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    normalized = x.float() * torch.rsqrt(variance + eps)
    return (normalized * weight.float()).to(x.dtype)


if triton is not None:

    @triton.jit
    def _rmsnorm_kernel(
        x_ptr,
        weight_ptr,
        output_ptr,
        row_stride: tl.constexpr,
        hidden_size: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < hidden_size
        x = tl.load(x_ptr + row * row_stride + offsets, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(x * x, axis=0) / hidden_size
        inverse_rms = tl.rsqrt(variance + eps)
        weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        output = x * inverse_rms * weight
        tl.store(output_ptr + row * row_stride + offsets, output, mask=mask)


def rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if triton is None:
        raise RuntimeError("Triton is not installed")
    if not x.is_cuda or not weight.is_cuda:
        raise ValueError("Triton RMSNorm requires CUDA tensors")
    if x.shape[-1] != weight.numel():
        raise ValueError("weight length must equal x.shape[-1]")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("inputs must be contiguous")
    hidden_size = x.shape[-1]
    block_size = triton.next_power_of_2(hidden_size)
    if block_size > 65536:
        raise ValueError("hidden size above 65536 is not supported by this educational kernel")
    rows = x.numel() // hidden_size
    output = torch.empty_like(x)
    num_warps = 4 if block_size < 4096 else 8
    _rmsnorm_kernel[(rows,)](
        x,
        weight,
        output,
        hidden_size,
        hidden_size,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return output
