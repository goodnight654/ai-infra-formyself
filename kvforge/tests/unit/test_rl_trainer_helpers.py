from __future__ import annotations

import pytest
import torch

from kvforge.rl.rollout_manager import Rollout
from kvforge.rl.trainer import _behavior_log_probs, _build_token_batch


class TinyTokenizer:
    eos_token_id = 99
    pad_token_id = 0

    def __call__(self, text, *, add_special_tokens):
        del text
        return {"input_ids": [10, 11] if add_special_tokens else [88]}


def test_token_batch_uses_exact_rollout_token_ids() -> None:
    batch, mask, lengths = _build_token_batch(
        TinyTokenizer(),
        ["p0", "p1"],
        ["text that must not be retokenized", "ditto"],
        max_prompt_len=8,
        max_completion_len=4,
        device=torch.device("cpu"),
        completion_token_ids=[(21, 22), (31,)],
    )

    assert batch["input_ids"].tolist() == [[10, 11, 21, 22], [10, 11, 31, 0]]
    assert mask.tolist() == [[0.0, 1.0, 1.0], [0.0, 1.0, 0.0]]
    assert lengths == [2, 1]


def test_behavior_log_probs_fill_only_completion_positions() -> None:
    rollouts = [
        Rollout(0, 0, "p", "a", 2, 0.1, "vllm", (21, 22), (-0.2, -0.3)),
        Rollout(1, 0, "q", "b", 1, 0.1, "vllm", (31,), (-0.4,)),
    ]
    mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    template = torch.tensor([[9.0, 9.0, 9.0], [8.0, 8.0, 8.0]], requires_grad=True)

    actual = _behavior_log_probs(rollouts, mask, template)

    assert torch.allclose(actual, torch.tensor([[9.0, -0.2, -0.3], [8.0, -0.4, 8.0]]))
    assert not actual.requires_grad


def test_behavior_log_probs_reject_misaligned_response() -> None:
    rollout = Rollout(0, 0, "p", "a", 2, 0.1, "vllm", (21, 22), (-0.2,))
    with pytest.raises(ValueError, match="1 behavior log-probs for 2"):
        _behavior_log_probs([rollout], torch.tensor([[1.0, 1.0]]), torch.zeros((1, 2)))
