"""A small, auditable GRPO implementation independent of TRL internals."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


def group_normalized_advantages(
    rewards: Tensor,
    *,
    epsilon: float = 1e-4,
) -> Tensor:
    """Normalize rewards within each prompt group.

    ``rewards`` is shaped ``[num_prompts, num_generations]``. Population
    standard deviation is deliberate: it is well-defined for all group sizes
    and matches the explicit mathematical reference used by the unit tests.
    """

    if rewards.ndim != 2:
        raise ValueError("rewards must have shape [num_prompts, num_generations]")
    if rewards.shape[1] < 2:
        raise ValueError("GRPO requires at least two generations per prompt")
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    scale = torch.sqrt(centered.square().mean(dim=1, keepdim=True) + epsilon)
    return centered / scale


def validate_grpo_inputs(
    current_log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    completion_mask: Tensor,
    *,
    clip_epsilon: float = 0.2,
    reference_log_probs: Tensor | None = None,
    beta: float = 0.0,
) -> None:
    if current_log_probs.shape != old_log_probs.shape:
        raise ValueError("current and old log probabilities must have equal shape")
    if completion_mask.shape != current_log_probs.shape:
        raise ValueError("completion_mask must match log probability shape")
    if advantages.ndim != 1 or advantages.shape[0] != current_log_probs.shape[0]:
        raise ValueError("advantages must contain one value per completion")
    if not 0 <= clip_epsilon < 1:
        raise ValueError("clip_epsilon must be in [0, 1)")
    if beta < 0:
        raise ValueError("beta must be non-negative")
    if reference_log_probs is not None and reference_log_probs.shape != current_log_probs.shape:
        raise ValueError("reference log probabilities must match policy log probabilities")


def grpo_loss(
    current_log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    completion_mask: Tensor,
    *,
    clip_epsilon: float = 0.2,
    reference_log_probs: Tensor | None = None,
    beta: float = 0.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute the clipped per-token GRPO objective and optional reverse KL.

    Log-probability tensors and ``completion_mask`` are ``[batch, tokens]``;
    advantages are one scalar per completion. The reverse-KL estimator is
    ``exp(ref-policy) - (ref-policy) - 1``, the non-negative estimator used by
    modern GRPO implementations.
    """

    validate_grpo_inputs(
        current_log_probs,
        old_log_probs,
        advantages,
        completion_mask,
        clip_epsilon=clip_epsilon,
        reference_log_probs=reference_log_probs,
        beta=beta,
    )

    log_ratio = current_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)
    expanded_advantage = advantages.unsqueeze(1)
    unclipped = ratio * expanded_advantage
    clipped = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * expanded_advantage
    policy_objective = torch.minimum(unclipped, clipped)

    if reference_log_probs is None or beta == 0:
        kl = torch.zeros_like(policy_objective)
    else:
        ref_delta = reference_log_probs - current_log_probs
        kl = torch.exp(ref_delta) - ref_delta - 1.0

    token_loss = -(policy_objective - beta * kl)
    mask = completion_mask.to(token_loss.dtype)
    sequence_denominator = mask.sum(dim=1).clamp_min(1.0)
    sequence_loss = (token_loss * mask).sum(dim=1) / sequence_denominator
    loss = sequence_loss.mean()
    metrics = {
        "loss": loss.detach(),
        "mean_ratio": ((ratio * mask).sum() / mask.sum().clamp_min(1.0)).detach(),
        "mean_kl": ((kl * mask).sum() / mask.sum().clamp_min(1.0)).detach(),
        "clip_fraction": (
            ((ratio - 1.0).abs().gt(clip_epsilon).to(mask.dtype) * mask).sum()
            / mask.sum().clamp_min(1.0)
        ).detach(),
    }
    return loss, metrics


@dataclass(frozen=True)
class GRPOAlgorithm:
    clip_epsilon: float = 0.2
    beta: float = 0.0
    advantage_epsilon: float = 1e-4
    loss_backend: str = "pytorch"

    def compute_advantages(self, rewards: Tensor) -> Tensor:
        return group_normalized_advantages(rewards, epsilon=self.advantage_epsilon)

    def compute_loss(
        self,
        current_log_probs: Tensor,
        old_log_probs: Tensor,
        advantages: Tensor,
        completion_mask: Tensor,
        reference_log_probs: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if self.loss_backend == "pytorch":
            loss_function = grpo_loss
        elif self.loss_backend == "triton":
            from kvforge.rl.triton_grpo import fused_grpo_loss

            loss_function = fused_grpo_loss
        else:
            raise ValueError(f"unsupported GRPO loss backend: {self.loss_backend}")
        return loss_function(
            current_log_probs,
            old_log_probs,
            advantages,
            completion_mask,
            clip_epsilon=self.clip_epsilon,
            reference_log_probs=reference_log_probs,
            beta=self.beta,
        )
