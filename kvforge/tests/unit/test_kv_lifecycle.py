import pytest

from kvforge.kv.lifecycle import EngineLifecycle, LifecycleController


def test_reset_requires_paused_or_syncing_state() -> None:
    lifecycle = LifecycleController()
    with pytest.raises(RuntimeError, match="paused"):
        lifecycle.record_prefix_reset()
    lifecycle.transition(EngineLifecycle.PAUSED)
    lifecycle.record_prefix_reset()
    assert lifecycle.prefix_reset_count == 1


def test_invalid_lifecycle_transition_is_rejected() -> None:
    lifecycle = LifecycleController()
    with pytest.raises(ValueError, match="invalid"):
        lifecycle.transition(EngineLifecycle.SYNCING)
