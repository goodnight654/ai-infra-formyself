import pytest

from kvforge.observability.colocate import (
    PhaseNvmlMonitor,
    combine_tp_worker_hashes,
    validate_phase_timeline,
)


def _worker(device: str, character: str, size: int) -> dict[str, object]:
    return {
        "device": device,
        "sha256": character * 64,
        "parameter_tensors": 10,
        "bytes": size,
    }


def test_tp_worker_digest_is_order_independent_and_shard_sensitive() -> None:
    first = combine_tp_worker_hashes([_worker("0", "a", 100), _worker("1", "b", 200)])
    reversed_order = combine_tp_worker_hashes(
        [_worker("1", "b", 200), _worker("0", "a", 100)]
    )
    changed = combine_tp_worker_hashes([_worker("0", "a", 100), _worker("1", "c", 200)])
    assert first == reversed_order
    assert first["combined_sha256"] != changed["combined_sha256"]
    assert first["bytes_total"] == 300
    assert first["devices"] == ["0", "1"]


def test_tp_worker_digest_rejects_ambiguous_or_invalid_workers() -> None:
    with pytest.raises(ValueError, match="not unique"):
        combine_tp_worker_hashes([_worker("0", "a", 100), _worker("0", "b", 200)])
    invalid = _worker("0", "x", 100)
    with pytest.raises(ValueError, match="invalid worker sha256"):
        combine_tp_worker_hashes([invalid])


def test_timeline_validator_does_not_hide_reordered_or_missing_events() -> None:
    timeline = [
        {"phase": "ready", "monotonic_offset_s": 1.0},
        {"phase": "sleeping", "monotonic_offset_s": 2.0},
        {"phase": "training", "monotonic_offset_s": 3.0},
    ]
    assert validate_phase_timeline(timeline, ("ready", "sleeping", "training")) == []
    failures = validate_phase_timeline(
        [timeline[0], {"phase": "training", "monotonic_offset_s": 0.5}],
        ("ready", "sleeping", "training"),
    )
    assert any("missing phases" in failure for failure in failures)
    assert any("not strictly increasing" in failure for failure in failures)


def test_phase_nvml_monitor_validates_configuration_without_touching_nvml() -> None:
    with pytest.raises(ValueError, match="non-empty unique"):
        PhaseNvmlMonitor([])
    with pytest.raises(ValueError, match="non-empty unique"):
        PhaseNvmlMonitor([0, 0])
    with pytest.raises(ValueError, match="positive"):
        PhaseNvmlMonitor([0, 1], interval_sec=0)
