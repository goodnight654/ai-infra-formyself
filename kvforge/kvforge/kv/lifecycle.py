"""State machine shared by future sleep, reset, and weight-sync operations."""

from __future__ import annotations

from enum import Enum


class EngineLifecycle(str, Enum):
    READY = "ready"
    PAUSED = "paused"
    SLEEPING = "sleeping"
    SYNCING = "syncing"
    FAILED = "failed"


_ALLOWED = {
    EngineLifecycle.READY: {EngineLifecycle.PAUSED, EngineLifecycle.SLEEPING, EngineLifecycle.FAILED},
    EngineLifecycle.PAUSED: {
        EngineLifecycle.READY,
        EngineLifecycle.SLEEPING,
        EngineLifecycle.SYNCING,
        EngineLifecycle.FAILED,
    },
    EngineLifecycle.SLEEPING: {EngineLifecycle.READY, EngineLifecycle.SYNCING, EngineLifecycle.FAILED},
    EngineLifecycle.SYNCING: {EngineLifecycle.READY, EngineLifecycle.FAILED},
    EngineLifecycle.FAILED: {EngineLifecycle.READY},
}


class LifecycleController:
    def __init__(self) -> None:
        self.state = EngineLifecycle.READY
        self.prefix_reset_count = 0

    def transition(self, target: EngineLifecycle | str) -> EngineLifecycle:
        target = EngineLifecycle(target)
        if target not in _ALLOWED[self.state]:
            raise ValueError(f"invalid lifecycle transition: {self.state.value} -> {target.value}")
        self.state = target
        return self.state

    def record_prefix_reset(self) -> None:
        if self.state not in {EngineLifecycle.PAUSED, EngineLifecycle.SYNCING}:
            raise RuntimeError("prefix cache reset requires a paused or syncing engine")
        self.prefix_reset_count += 1
