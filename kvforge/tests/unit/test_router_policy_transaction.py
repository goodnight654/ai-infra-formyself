from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvforge.kv.policy_transaction import InFlightRequestRegistry
from kvforge.kv.policy_version import PolicyVersionManager, WeightHashMismatchError
from kvforge.serve.router import KVRouterService


def _service(tmp_path: Path) -> KVRouterService:
    service = object.__new__(KVRouterService)
    service._policy_update_lock = asyncio.Lock()
    service.inflight = InFlightRequestRegistry()
    service.policy_manager = PolicyVersionManager(
        tmp_path / "policy.json",
        initial_weight_hash="v0",
    )
    service.router = SimpleNamespace(
        replicas=[],
        clear_prefix_owners=lambda: None,
    )
    service.metrics = SimpleNamespace(policy_updates=0)

    async def reset_prefix_cache() -> dict[str, int]:
        return {"replica-0": 200}

    service.reset_prefix_cache = reset_prefix_cache  # type: ignore[method-assign]
    return service


def test_service_abort_then_publishes_verified_policy(tmp_path: Path) -> None:
    async def scenario() -> None:
        service = _service(tmp_path)
        cancelled = asyncio.Event()

        async def request() -> None:
            service.inflight.register_current()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            finally:
                service.inflight.complete_current()

        task = asyncio.create_task(request())
        while service.inflight.active_count != 1:
            await asyncio.sleep(0)
        result = await service.update_policy(
            weight_hash="v1",
            receiver_weight_hash="v1",
            last_sync_step=1,
            reset_cache=True,
            inflight_mode="abort",
            inflight_timeout_s=1.0,
        )
        await asyncio.gather(task, return_exceptions=True)
        assert cancelled.is_set()
        assert result["inflight"]["aborted"] == 1
        assert result["receiver_hash_verified"] is True
        assert result["policy"]["policy_version"] == 1
        assert service.metrics.policy_updates == 1
        assert service.inflight.accepting

    asyncio.run(scenario())


def test_service_hash_mismatch_keeps_old_policy_visible(tmp_path: Path) -> None:
    async def scenario() -> None:
        service = _service(tmp_path)
        before = service.policy_manager.state
        with pytest.raises(WeightHashMismatchError):
            await service.update_policy(
                weight_hash="expected",
                receiver_weight_hash="corrupted",
                last_sync_step=1,
                reset_cache=False,
                inflight_mode="reject",
            )
        assert service.policy_manager.refresh() == before
        assert service.metrics.policy_updates == 0
        assert service.inflight.accepting

    asyncio.run(scenario())
