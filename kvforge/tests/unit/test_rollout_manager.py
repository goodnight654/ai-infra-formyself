from __future__ import annotations

import threading
import time

from kvforge.rl import rollout_manager
from kvforge.rl.rollout_manager import VLLMRolloutBackend


def test_vllm_rollout_submits_prompt_groups_concurrently_and_preserves_order(
    monkeypatch,
) -> None:
    barrier = threading.Barrier(2, timeout=1)

    def fake_request(method, url, payload, timeout):
        del method, url, timeout
        barrier.wait()
        time.sleep(0.01)
        assert payload["logprobs"] == 1
        assert payload["return_token_ids"] is True
        prompt = payload["prompt"]
        return (
            {
                "choices": [
                    {
                        "index": 1,
                        "text": f"{prompt}-b",
                        "token_ids": [2],
                        "logprobs": {"token_logprobs": [-0.2]},
                    },
                    {
                        "index": 0,
                        "text": f"{prompt}-a",
                        "token_ids": [1],
                        "logprobs": {"token_logprobs": [-0.1]},
                    },
                ]
            },
            0.02,
        )

    monkeypatch.setattr(rollout_manager, "_json_request", fake_request)
    backend = VLLMRolloutBackend("http://127.0.0.1:1", "test")
    output = backend.generate(
        ["p0", "p1"],
        num_generations=2,
        max_tokens=4,
        temperature=0.8,
        top_p=0.9,
        seed=1,
        cache_salt="test",
    )

    assert [(item.prompt_index, item.generation_index) for item in output] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert [item.completion for item in output] == ["p0-a", "p0-b", "p1-a", "p1-b"]
    assert [item.token_ids for item in output] == [(1,), (2,), (1,), (2,)]
    assert [item.token_log_probs for item in output] == [(-0.1,), (-0.2,), (-0.1,), (-0.2,)]
