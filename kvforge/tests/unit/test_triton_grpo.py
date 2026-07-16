from __future__ import annotations

import pytest
import torch

from kvforge.rl.grpo import GRPOAlgorithm, grpo_loss
from kvforge.rl.triton_grpo import fused_grpo_loss


def _cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Triton GRPO tests")
    return torch.device("cuda:0")


@pytest.mark.parametrize("with_reference", [False, True])
def test_triton_grpo_matches_pytorch_loss_metrics_and_gradient(
    with_reference: bool,
) -> None:
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(20260716)
    old = -torch.rand((7, 37), device=device, generator=generator) * 4
    current_base = old + torch.randn((7, 37), device=device, generator=generator) * 0.15
    advantages = torch.randn((7,), device=device, generator=generator)
    mask = torch.zeros((7, 37), device=device)
    for row, (start, end) in enumerate(((0, 0), (0, 3), (4, 20), (1, 37), (20, 36), (0, 37), (9, 28))):
        mask[row, start:end] = 1
    reference = (
        current_base + torch.randn((7, 37), device=device, generator=generator) * 0.1
        if with_reference
        else None
    )
    beta = 0.07 if with_reference else 0.0

    pytorch_current = current_base.clone().requires_grad_(True)
    pytorch_loss, pytorch_metrics = grpo_loss(
        pytorch_current,
        old,
        advantages,
        mask,
        reference_log_probs=reference,
        beta=beta,
    )
    pytorch_loss.backward()

    triton_current = current_base.clone().requires_grad_(True)
    triton_loss, triton_metrics = fused_grpo_loss(
        triton_current,
        old,
        advantages,
        mask,
        reference_log_probs=reference,
        beta=beta,
    )
    triton_loss.backward()

    torch.testing.assert_close(triton_loss, pytorch_loss, atol=2e-6, rtol=2e-6)
    for name in pytorch_metrics:
        torch.testing.assert_close(
            triton_metrics[name], pytorch_metrics[name], atol=2e-6, rtol=2e-6
        )
    torch.testing.assert_close(
        triton_current.grad,
        pytorch_current.grad,
        atol=2e-6,
        rtol=2e-6,
    )


def test_grpo_algorithm_selects_triton_backend() -> None:
    device = _cuda()
    current = torch.tensor([[0.0, -0.1]], device=device, requires_grad=True)
    loss, metrics = GRPOAlgorithm(loss_backend="triton").compute_loss(
        current,
        current.detach(),
        torch.tensor([1.0], device=device),
        torch.ones_like(current),
    )
    loss.backward()
    assert metrics["mean_ratio"].item() == pytest.approx(1.0)
    assert current.grad is not None


def test_triton_grpo_propagates_scaled_gradient_through_noncontiguous_view() -> None:
    device = _cuda()
    base = torch.linspace(-1.0, 1.0, 48, device=device).reshape(4, 12)
    old = (base[:, ::2] - 0.05).contiguous()
    advantages = torch.tensor([1.0, -0.5, 0.25, -1.25], device=device)
    mask = torch.tensor(
        [[1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]],
        device=device,
        dtype=torch.float32,
    )

    pytorch_base = base.clone().requires_grad_(True)
    pytorch_loss, _ = grpo_loss(
        pytorch_base[:, ::2], old, advantages, mask, clip_epsilon=0.2
    )
    (pytorch_loss * 2.5).backward()

    triton_base = base.clone().requires_grad_(True)
    triton_loss, _ = fused_grpo_loss(
        triton_base[:, ::2], old, advantages, mask, clip_epsilon=0.2
    )
    (triton_loss * 2.5).backward()

    torch.testing.assert_close(
        triton_base.grad,
        pytorch_base.grad,
        atol=2e-6,
        rtol=2e-6,
    )


def test_triton_backend_rejects_cpu_tensors() -> None:
    current = torch.zeros((1, 2), requires_grad=True)
    with pytest.raises(ValueError, match="requires CUDA"):
        fused_grpo_loss(
            current,
            current.detach(),
            torch.ones(1),
            torch.ones_like(current),
        )


def test_triton_backend_rejects_bfloat16_log_probs() -> None:
    device = _cuda()
    current = torch.zeros((1, 2), device=device, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(ValueError, match="requires float32"):
        fused_grpo_loss(
            current,
            current.detach(),
            torch.ones(1, device=device),
            torch.ones_like(current),
        )
