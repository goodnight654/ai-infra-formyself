"""Triton-fused GRPO token objective with an explicit autograd backward."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
from torch import Tensor


@lru_cache(maxsize=1)
def _kernels() -> tuple[Any, Any, Any]:
    """Define kernels lazily so importing CPU-only KVForge does not require Triton."""

    import triton
    import triton.language as tl

    @triton.jit
    def forward_kernel(
        current_ptr,
        old_ptr,
        advantage_ptr,
        mask_ptr,
        reference_ptr,
        loss_partial_ptr,
        ratio_partial_ptr,
        kl_partial_ptr,
        clip_partial_ptr,
        mask_partial_ptr,
        num_tokens,
        num_blocks,
        clip_epsilon,
        beta,
        HAS_KL: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        block = tl.program_id(0)
        row = tl.program_id(1)
        columns = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = columns < num_tokens
        offsets = row * num_tokens + columns

        current = tl.load(current_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
        old = tl.load(old_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
        mask_values = tl.load(mask_ptr + offsets, mask=valid, other=0.0).to(
            tl.float32
        )
        advantage = tl.load(advantage_ptr + row).to(tl.float32)

        ratio = tl.exp(current - old)
        lower = 1.0 - clip_epsilon
        upper = 1.0 + clip_epsilon
        clipped_ratio = tl.minimum(tl.maximum(ratio, lower), upper)
        policy_objective = tl.minimum(
            ratio * advantage,
            clipped_ratio * advantage,
        )

        if HAS_KL:
            reference = tl.load(reference_ptr + offsets, mask=valid, other=0.0).to(
                tl.float32
            )
            ref_delta = reference - current
            kl = tl.exp(ref_delta) - ref_delta - 1.0
        else:
            kl = tl.zeros((BLOCK_SIZE,), tl.float32)

        token_loss = -(policy_objective - beta * kl)
        clip_indicator = (tl.abs(ratio - 1.0) > clip_epsilon).to(tl.float32)
        output_offset = row * num_blocks + block
        tl.store(loss_partial_ptr + output_offset, tl.sum(token_loss * mask_values))
        tl.store(ratio_partial_ptr + output_offset, tl.sum(ratio * mask_values))
        tl.store(kl_partial_ptr + output_offset, tl.sum(kl * mask_values))
        tl.store(
            clip_partial_ptr + output_offset,
            tl.sum(clip_indicator * mask_values),
        )
        tl.store(mask_partial_ptr + output_offset, tl.sum(mask_values))

    @triton.jit
    def backward_kernel(
        current_ptr,
        old_ptr,
        advantage_ptr,
        mask_ptr,
        reference_ptr,
        denominator_ptr,
        grad_loss_ptr,
        grad_current_ptr,
        total_elements,
        num_tokens,
        batch_size,
        clip_epsilon,
        beta,
        HAS_KL: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offsets < total_elements
        rows = offsets // num_tokens
        current = tl.load(current_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
        old = tl.load(old_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
        mask_values = tl.load(mask_ptr + offsets, mask=valid, other=0.0).to(
            tl.float32
        )
        advantages = tl.load(advantage_ptr + rows, mask=valid, other=0.0).to(
            tl.float32
        )

        ratio = tl.exp(current - old)
        lower = 1.0 - clip_epsilon
        upper = 1.0 + clip_epsilon
        clipped_ratio = tl.minimum(tl.maximum(ratio, lower), upper)
        unclipped = ratio * advantages
        clipped = clipped_ratio * advantages
        d_unclipped = ratio * advantages
        inside_clip = (ratio >= lower) & (ratio <= upper)
        d_clipped = tl.where(inside_clip, ratio * advantages, 0.0)
        d_policy = tl.where(
            unclipped < clipped,
            d_unclipped,
            tl.where(
                unclipped > clipped,
                d_clipped,
                0.5 * (d_unclipped + d_clipped),
            ),
        )

        if HAS_KL:
            reference = tl.load(reference_ptr + offsets, mask=valid, other=0.0).to(
                tl.float32
            )
            d_kl = 1.0 - tl.exp(reference - current)
        else:
            d_kl = tl.zeros((BLOCK_SIZE,), tl.float32)

        denominators = tl.load(denominator_ptr + rows, mask=valid, other=1.0)
        upstream = tl.load(grad_loss_ptr).to(tl.float32)
        gradient = (
            upstream
            * mask_values
            * (-d_policy + beta * d_kl)
            / (batch_size * denominators)
        )
        tl.store(grad_current_ptr + offsets, gradient, mask=valid)

    return triton, forward_kernel, backward_kernel


class _FusedGRPOLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        current: Tensor,
        old: Tensor,
        advantages: Tensor,
        mask: Tensor,
        reference: Tensor,
        clip_epsilon: float,
        beta: float,
        has_kl: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        triton, forward_kernel, _ = _kernels()
        batch_size, num_tokens = current.shape
        block_size = 256
        num_blocks = triton.cdiv(num_tokens, block_size)
        partial_shape = (batch_size, num_blocks)
        partials = [
            torch.empty(partial_shape, device=current.device, dtype=torch.float32)
            for _ in range(5)
        ]
        forward_kernel[(num_blocks, batch_size)](
            current,
            old,
            advantages,
            mask,
            reference,
            *partials,
            num_tokens=num_tokens,
            num_blocks=num_blocks,
            clip_epsilon=clip_epsilon,
            beta=beta,
            HAS_KL=has_kl,
            BLOCK_SIZE=block_size,
        )

        row_mask = partials[4].sum(dim=1)
        denominators = row_mask.clamp_min(1.0)
        loss = (partials[0].sum(dim=1) / denominators).mean()
        total_mask = row_mask.sum().clamp_min(1.0)
        mean_ratio = partials[1].sum() / total_mask
        mean_kl = partials[2].sum() / total_mask
        clip_fraction = partials[3].sum() / total_mask

        ctx.save_for_backward(
            current,
            old,
            advantages,
            mask,
            reference,
            denominators,
        )
        ctx.clip_epsilon = clip_epsilon
        ctx.beta = beta
        ctx.has_kl = has_kl
        ctx.mark_non_differentiable(mean_ratio, mean_kl, clip_fraction)
        return loss, mean_ratio, mean_kl, clip_fraction

    @staticmethod
    def backward(
        ctx: Any,
        grad_loss: Tensor,
        _grad_ratio: Tensor | None,
        _grad_kl: Tensor | None,
        _grad_clip: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        if grad_loss is None:
            return (None,) * 8
        triton, _, backward_kernel = _kernels()
        current, old, advantages, mask, reference, denominators = ctx.saved_tensors
        batch_size, num_tokens = current.shape
        total_elements = current.numel()
        grad_current = torch.empty_like(current)
        block_size = 256
        backward_kernel[(triton.cdiv(total_elements, block_size),)](
            current,
            old,
            advantages,
            mask,
            reference,
            denominators,
            grad_loss.contiguous(),
            grad_current,
            total_elements=total_elements,
            num_tokens=num_tokens,
            batch_size=batch_size,
            clip_epsilon=ctx.clip_epsilon,
            beta=ctx.beta,
            HAS_KL=ctx.has_kl,
            BLOCK_SIZE=block_size,
        )
        return grad_current, None, None, None, None, None, None, None


def fused_grpo_loss(
    current_log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    completion_mask: Tensor,
    *,
    clip_epsilon: float = 0.2,
    reference_log_probs: Tensor | None = None,
    beta: float = 0.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Run a fused per-token GRPO objective without full-sized intermediates.

    The forward kernel emits only per-row/per-tile partial reductions. The
    backward kernel computes the analytical gradient for current log-probs;
    old/reference policy tensors and advantages are treated as fixed inputs,
    matching the trainer's behavior-policy semantics.
    """

    from kvforge.rl.grpo import validate_grpo_inputs

    validate_grpo_inputs(
        current_log_probs,
        old_log_probs,
        advantages,
        completion_mask,
        clip_epsilon=clip_epsilon,
        reference_log_probs=reference_log_probs,
        beta=beta,
    )
    if not current_log_probs.is_cuda:
        raise ValueError("Triton GRPO loss requires CUDA tensors")
    if current_log_probs.dtype != torch.float32:
        raise ValueError(
            "Triton GRPO loss requires float32 log-probs; the KVForge trainer "
            "converts BF16 model logits to float32 before log-softmax"
        )
    tensors = [old_log_probs, advantages, completion_mask]
    if reference_log_probs is not None:
        tensors.append(reference_log_probs)
    if any(tensor.device != current_log_probs.device for tensor in tensors):
        raise ValueError("all Triton GRPO inputs must be on the same CUDA device")
    fixed_inputs = [old_log_probs, advantages]
    if reference_log_probs is not None:
        fixed_inputs.append(reference_log_probs)
    if any(tensor.requires_grad for tensor in fixed_inputs):
        raise ValueError(
            "old/reference log probabilities and advantages must be fixed inputs"
        )

    current = current_log_probs.contiguous()
    old = old_log_probs.contiguous()
    advantage = advantages.contiguous()
    mask = completion_mask.contiguous()
    has_kl = reference_log_probs is not None and beta != 0
    reference = (
        reference_log_probs.contiguous()
        if reference_log_probs is not None
        else current.detach()
    )
    loss, mean_ratio, mean_kl, clip_fraction = _FusedGRPOLoss.apply(
        current,
        old,
        advantage,
        mask,
        reference,
        float(clip_epsilon),
        float(beta),
        has_kl,
    )
    return loss, {
        "loss": loss.detach(),
        "mean_ratio": mean_ratio.detach(),
        "mean_kl": mean_kl.detach(),
        "clip_fraction": clip_fraction.detach(),
    }
