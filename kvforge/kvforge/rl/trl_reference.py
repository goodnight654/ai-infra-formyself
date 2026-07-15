"""Numerical adapter to the installed TRL GRPOTrainer loss implementation."""

from __future__ import annotations

import hashlib
import inspect
from collections import defaultdict
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import torch
from torch import Tensor, nn


class _LocalAccelerator:
    num_processes = 1
    sync_gradients = True

    @staticmethod
    def gather(value: Tensor) -> Tensor:
        return value

    @staticmethod
    def gather_for_metrics(value: Tensor) -> Tensor:
        return value


def trl_grpo_loss(
    current_log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    completion_mask: Tensor,
    *,
    clip_epsilon: float = 0.2,
    reference_log_probs: Tensor | None = None,
    beta: float = 0.0,
) -> tuple[Tensor, dict[str, Any]]:
    """Execute TRL's real ``GRPOTrainer._compute_loss`` on supplied log-probs.

    A minimal trainer shell replaces only model forward with the caller's
    tensors. Ratio, clipping, KL, masking, normalization, and backward remain
    the installed TRL implementation rather than a copied formula.
    """

    try:
        import trl
        from trl.trainer.grpo_trainer import GRPOTrainer
    except ModuleNotFoundError as exc:
        raise RuntimeError("TRL reference requires the optional trl dependency") from exc
    if current_log_probs.shape != old_log_probs.shape:
        raise ValueError("current and old log probabilities must have equal shape")
    if completion_mask.shape != current_log_probs.shape:
        raise ValueError("completion_mask must match log probability shape")
    if advantages.ndim != 1 or advantages.shape[0] != current_log_probs.shape[0]:
        raise ValueError("advantages must contain one value per completion")

    trainer = object.__new__(GRPOTrainer)
    model = nn.Identity()
    trainer.model = model
    trainer.top_entropy_quantile = 1.0
    trainer.aux_loss_enabled = False
    trainer.off_policy_mask_threshold = None
    trainer.importance_sampling_level = "token"
    trainer.beta = beta
    trainer.loss_type = "grpo"
    trainer.epsilon_low = clip_epsilon
    trainer.epsilon_high = clip_epsilon
    trainer.args = SimpleNamespace(
        delta=None,
        use_bias_correction_kl=False,
    )
    trainer.use_vllm = False
    trainer.vllm_importance_sampling_correction = False
    trainer._entropy_bonus_enabled = False
    trainer.current_gradient_accumulation_steps = 1
    trainer.accelerator = _LocalAccelerator()
    trainer._metrics = {
        "train": defaultdict(list),
        "eval": defaultdict(list),
    }

    def supplied_log_probs(
        self: Any,
        _model: nn.Module,
        _input_ids: Tensor,
        _attention_mask: Tensor,
        _logits_to_keep: int,
        **_: Any,
    ) -> tuple[Tensor, Tensor, None]:
        return current_log_probs, torch.zeros_like(current_log_probs), None

    trainer._get_per_token_logps_and_entropies = MethodType(
        supplied_log_probs,
        trainer,
    )
    batch_size, tokens = current_log_probs.shape
    device = current_log_probs.device
    inputs: dict[str, Tensor] = {
        "prompt_ids": torch.zeros((batch_size, 1), dtype=torch.long, device=device),
        "prompt_mask": torch.ones((batch_size, 1), dtype=torch.float32, device=device),
        "completion_ids": torch.zeros(
            (batch_size, tokens), dtype=torch.long, device=device
        ),
        "completion_mask": completion_mask,
        "advantages": advantages,
        "old_per_token_logps": old_log_probs,
    }
    if beta:
        if reference_log_probs is None:
            raise ValueError("reference_log_probs are required when beta is non-zero")
        inputs["ref_per_token_logps"] = reference_log_probs
    loss = GRPOTrainer._compute_loss(trainer, model, inputs)
    source_path = Path(inspect.getsourcefile(GRPOTrainer) or "").resolve()
    source_sha256 = (
        hashlib.sha256(source_path.read_bytes()).hexdigest()
        if source_path.is_file()
        else None
    )
    return loss, {
        "trl_version": trl.__version__,
        "source_path": str(source_path),
        "source_sha256": source_sha256,
        "loss_type": "grpo",
        "importance_sampling_level": "token",
        "gradient_accumulation_steps": 1,
    }
