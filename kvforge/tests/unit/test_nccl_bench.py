from __future__ import annotations

import pytest

from kvforge.hardware.nccl_bench import algorithmic_payload_bytes, bus_bandwidth_factor


def test_collective_bus_bandwidth_factors_for_two_ranks() -> None:
    assert bus_bandwidth_factor("all_reduce", 2) == 1.0
    assert bus_bandwidth_factor("all_gather", 2) == 0.5
    assert bus_bandwidth_factor("broadcast", 2) == 1.0


def test_unknown_collective_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported collective"):
        bus_bandwidth_factor("reduce_scatter", 2)


def test_all_gather_algorithmic_payload_is_the_concatenated_output() -> None:
    assert algorithmic_payload_bytes("all_gather", 64 * 1024**2, 2) == 128 * 1024**2
    assert algorithmic_payload_bytes("all_reduce", 64 * 1024**2, 2) == 64 * 1024**2

