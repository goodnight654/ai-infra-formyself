"""In-flight request coordination for policy/cache update transactions."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class InFlightMode(str, Enum):
    REJECT = "reject"
    DRAIN = "drain"
    ABORT = "abort"


class InFlightUpdateError(RuntimeError):
    """The requested quiesce policy could not establish a safe update point."""


@dataclass(frozen=True)
class QuiesceResult:
    mode: str
    active_before: int
    active_after: int
    aborted: int
    drained: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InFlightRequestRegistry:
    """Track proxy tasks and establish a no-request policy commit point.

    Registration and the ``accepting`` transition run synchronously on the
    same asyncio event loop. Therefore no new registered request can enter
    between quiescing the registry and publishing the next policy version.
    Callers must invoke ``resume`` in a ``finally`` block after ``quiesce``.
    """

    def __init__(self) -> None:
        self._accepting = True
        self._tasks: set[asyncio.Task[Any]] = set()

    @property
    def accepting(self) -> bool:
        return self._accepting

    @property
    def active_count(self) -> int:
        self._discard_finished()
        return len(self._tasks)

    def register_current(self) -> asyncio.Task[Any]:
        if not self._accepting:
            raise InFlightUpdateError("policy update is quiescing new requests")
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("request registration requires an asyncio task")
        self._tasks.add(task)
        return task

    def complete_current(self) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._tasks.discard(task)

    def _discard_finished(self) -> None:
        self._tasks = {task for task in self._tasks if not task.done()}

    async def quiesce(
        self,
        mode: InFlightMode | str,
        *,
        timeout_s: float = 30.0,
    ) -> QuiesceResult:
        mode = InFlightMode(mode)
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._accepting = False
        self._discard_finished()
        current = asyncio.current_task()
        tasks = [task for task in self._tasks if task is not current]
        active_before = len(tasks)
        if mode is InFlightMode.REJECT and tasks:
            raise InFlightUpdateError(
                f"cannot update policy while {active_before} requests are in flight"
            )
        if mode is InFlightMode.ABORT:
            for task in tasks:
                task.cancel("aborted for policy/cache update")
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=timeout_s,
                )
            except TimeoutError as exc:
                raise InFlightUpdateError(
                    f"timed out waiting for {len(tasks)} in-flight requests"
                ) from exc
        self._discard_finished()
        active_after = len([task for task in self._tasks if task is not current])
        if active_after:
            raise InFlightUpdateError(
                f"{active_after} requests remained active after {mode.value}"
            )
        return QuiesceResult(
            mode=mode.value,
            active_before=active_before,
            active_after=active_after,
            aborted=active_before if mode is InFlightMode.ABORT else 0,
            drained=active_before if mode is InFlightMode.DRAIN else 0,
        )

    def resume(self) -> None:
        self._accepting = True
