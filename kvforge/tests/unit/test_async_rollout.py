from __future__ import annotations

import threading
import time

import pytest

from kvforge.rl.async_rollout import AsyncRolloutPipeline, RolloutRequest, RolloutResult
from kvforge.rl.rollout_manager import Rollout


class BlockingBackend:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def generate(self, prompts, **kwargs):
        del kwargs
        self.started.set()
        assert self.release.wait(timeout=1)
        return [Rollout(0, 0, prompts[0], "answer", 1, 0.01, "fake", (7,), (-0.3,))]


def request(policy_version: int = 3) -> RolloutRequest:
    return RolloutRequest(
        step=4,
        prompts=("question",),
        policy_version=policy_version,
        cache_salt="policy-v3",
        num_generations=1,
        max_tokens=8,
        temperature=0.8,
        top_p=0.95,
        seed=7,
    )


def test_async_pipeline_overlaps_caller_work_and_bounds_in_flight() -> None:
    backend = BlockingBackend()
    with AsyncRolloutPipeline(backend) as pipeline:
        pipeline.submit(request())
        assert backend.started.wait(timeout=1)
        assert pipeline.in_flight
        with pytest.raises(RuntimeError, match="already in flight"):
            pipeline.submit(request())
        # This represents useful trainer work running while generation waits.
        time.sleep(0.01)
        backend.release.set()
        result, wait_s = pipeline.take()

    assert result.request.step == 4
    assert result.policy_lag(4) == 1
    assert result.rollout_wall_s >= 0.01
    assert wait_s >= 0


def test_policy_lag_rejects_future_policy() -> None:
    result = RolloutResult(request(4), (), 1.0, 1.0, 2.0)
    with pytest.raises(RuntimeError, match="newer than the trainer"):
        result.policy_lag(3)
