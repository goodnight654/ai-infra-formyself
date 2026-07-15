from __future__ import annotations

import pytest
import torch

from kvforge.rl.grpo import grpo_loss
from kvforge.rl.trl_reference import trl_grpo_loss


def test_installed_trl_grpo_loss_and_gradient_match() -> None:
    pytest.importorskip("trl")
    torch.manual_seed(17)
    current = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
    old = torch.randn(4, 5, dtype=torch.float64)
    advantages = torch.tensor([1.0, -0.5, 0.25, -1.5], dtype=torch.float64)
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        dtype=torch.float64,
    )
    reference = torch.randn(4, 5, dtype=torch.float64)
    ours, _ = grpo_loss(
        current,
        old,
        advantages,
        mask,
        clip_epsilon=0.2,
        reference_log_probs=reference,
        beta=0.04,
    )
    ours_gradient = torch.autograd.grad(ours, current, retain_graph=True)[0]
    trl_loss, provenance = trl_grpo_loss(
        current,
        old,
        advantages,
        mask,
        clip_epsilon=0.2,
        reference_log_probs=reference,
        beta=0.04,
    )
    trl_gradient = torch.autograd.grad(trl_loss, current)[0]
    torch.testing.assert_close(ours, trl_loss, rtol=0, atol=1e-12)
    torch.testing.assert_close(ours_gradient, trl_gradient, rtol=0, atol=1e-12)
    assert provenance["trl_version"]
    assert provenance["source_sha256"]
