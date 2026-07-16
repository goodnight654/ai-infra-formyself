from __future__ import annotations

import asyncio

import pytest

from kvforge.kv.policy_transaction import (
    InFlightRequestRegistry,
    InFlightUpdateError,
)


async def _wait_for_active(registry: InFlightRequestRegistry, expected: int) -> None:
    for _ in range(100):
        if registry.active_count == expected:
            return
        await asyncio.sleep(0)
    raise AssertionError(f"active requests did not reach {expected}")


def test_abort_cancels_every_registered_request_and_reopens_gate() -> None:
    async def scenario() -> None:
        registry = InFlightRequestRegistry()
        cancelled: list[int] = []

        async def request(index: int) -> None:
            registry.register_current()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(index)
                raise
            finally:
                registry.complete_current()

        tasks = [asyncio.create_task(request(index)) for index in range(12)]
        await _wait_for_active(registry, 12)
        result = await registry.quiesce("abort", timeout_s=1.0)
        assert result.active_before == 12
        assert result.active_after == 0
        assert result.aborted == 12
        assert sorted(cancelled) == list(range(12))
        assert not registry.accepting
        registry.resume()
        assert registry.accepting
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(scenario())


def test_reject_preserves_active_request_and_reports_conflict() -> None:
    async def scenario() -> None:
        registry = InFlightRequestRegistry()
        release = asyncio.Event()

        async def request() -> None:
            registry.register_current()
            try:
                await release.wait()
            finally:
                registry.complete_current()

        task = asyncio.create_task(request())
        await _wait_for_active(registry, 1)
        with pytest.raises(InFlightUpdateError, match="1 requests"):
            await registry.quiesce("reject", timeout_s=1.0)
        assert not task.done()
        registry.resume()
        release.set()
        await task
        assert registry.active_count == 0

    asyncio.run(scenario())
