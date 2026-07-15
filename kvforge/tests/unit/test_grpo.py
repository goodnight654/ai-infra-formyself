import pytest
import torch

from kvforge.rl.grpo import group_normalized_advantages, grpo_loss


def test_group_advantages_are_zero_mean_and_match_reference() -> None:
    rewards = torch.tensor([[1.0, 2.0, 5.0, 8.0], [4.0, 4.0, 4.0, 4.0]])
    actual = group_normalized_advantages(rewards, epsilon=1e-4)
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    expected = centered / torch.sqrt((centered**2).mean(dim=1, keepdim=True) + 1e-4)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.mean(dim=1), torch.zeros(2), atol=1e-6, rtol=0)


def test_grpo_clipped_loss_matches_scalar_reference() -> None:
    current = torch.tensor([[0.1, -0.2], [0.5, 0.0]], requires_grad=True)
    old = torch.tensor([[0.0, -0.1], [0.1, 0.0]])
    advantages = torch.tensor([1.5, -0.5])
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    loss, metrics = grpo_loss(current, old, advantages, mask, clip_epsilon=0.2)

    terms = []
    for row in range(2):
        tokens = []
        for column in range(2):
            if not mask[row, column]:
                continue
            ratio = torch.exp(current[row, column] - old[row, column])
            clipped_ratio = torch.clamp(ratio, 0.8, 1.2)
            tokens.append(-torch.minimum(ratio * advantages[row], clipped_ratio * advantages[row]))
        terms.append(torch.stack(tokens).mean())
    expected = torch.stack(terms).mean()
    torch.testing.assert_close(loss, expected)
    assert metrics["clip_fraction"].item() == pytest.approx(1 / 3)
    loss.backward()
    assert torch.isfinite(current.grad).all()


def test_grpo_reverse_kl_is_non_negative() -> None:
    current = torch.tensor([[0.0, -1.0]])
    old = current.clone()
    reference = torch.tensor([[-0.2, -0.5]])
    loss, metrics = grpo_loss(
        current,
        old,
        torch.tensor([0.0]),
        torch.ones_like(current),
        reference_log_probs=reference,
        beta=0.1,
    )
    assert loss.item() >= 0
    assert metrics["mean_kl"].item() >= 0


def test_grpo_rejects_single_generation() -> None:
    with pytest.raises(ValueError, match="at least two"):
        group_normalized_advantages(torch.tensor([[1.0]]))
