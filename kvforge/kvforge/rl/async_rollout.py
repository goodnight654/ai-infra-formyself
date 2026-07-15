"""A bounded one-step rollout prefetch pipeline for asynchronous GRPO."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from kvforge.rl.rollout_manager import Rollout, RolloutBackend


@dataclass(frozen=True)
class RolloutRequest:
    step: int
    prompts: tuple[str, ...]
    policy_version: int
    cache_salt: str
    num_generations: int
    max_tokens: int
    temperature: float
    top_p: float
    seed: int


@dataclass(frozen=True)
class RolloutResult:
    request: RolloutRequest
    rollouts: tuple[Rollout, ...]
    submitted_at: float
    started_at: float
    completed_at: float

    @property
    def rollout_wall_s(self) -> float:
        return self.completed_at - self.started_at

    @property
    def queue_wait_s(self) -> float:
        return self.started_at - self.submitted_at

    def policy_lag(self, trainer_policy_version: int) -> int:
        lag = trainer_policy_version - self.request.policy_version
        if lag < 0:
            raise RuntimeError(
                "rollout policy version is newer than the trainer: "
                f"rollout={self.request.policy_version}, trainer={trainer_policy_version}"
            )
        return lag


class AsyncRolloutPipeline:
    """Keep at most one future rollout in flight.

    The trainer drains the future before mutating vLLM weights. This gives real
    rollout/update overlap while bounding staleness to one policy version and
    preventing generation from racing a weight-sync operation.
    """

    def __init__(self, backend: RolloutBackend) -> None:
        self.backend = backend
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvforge-rollout")
        self._future: Future[RolloutResult] | None = None

    def submit(self, request: RolloutRequest) -> None:
        if self._future is not None:
            raise RuntimeError("one rollout is already in flight")
        submitted_at = time.perf_counter()

        def generate() -> RolloutResult:
            started_at = time.perf_counter()
            rollouts = self.backend.generate(
                list(request.prompts),
                num_generations=request.num_generations,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                seed=request.seed,
                cache_salt=request.cache_salt,
            )
            return RolloutResult(
                request=request,
                rollouts=tuple(rollouts),
                submitted_at=submitted_at,
                started_at=started_at,
                completed_at=time.perf_counter(),
            )

        self._future = self._executor.submit(generate)

    def take(self) -> tuple[RolloutResult, float]:
        if self._future is None:
            raise RuntimeError("no rollout is in flight")
        wait_started = time.perf_counter()
        try:
            result = self._future.result()
        finally:
            self._future = None
        return result, time.perf_counter() - wait_started

    @property
    def in_flight(self) -> bool:
        return self._future is not None

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)

    def __enter__(self) -> "AsyncRolloutPipeline":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


__all__ = ["AsyncRolloutPipeline", "RolloutRequest", "RolloutResult"]
