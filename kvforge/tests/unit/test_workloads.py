from __future__ import annotations

import pytest

from kvforge.benchmark.workloads import (
    build_mixed_workload,
    exact_token_prompt,
    prompt_token_id,
)


def test_exact_token_prompt_has_requested_length() -> None:
    assert exact_token_prompt(4, 100) == [100, 100, 100, 100]
    assert prompt_token_id(100, 3, unique=True) == 103
    assert prompt_token_id(100, 3, unique=False) == 100


def test_invalid_prompt_length_is_rejected() -> None:
    with pytest.raises(ValueError):
        exact_token_prompt(0, 100)


def test_mixed_workload_has_requested_ratio_and_interleaving() -> None:
    requests = build_mixed_workload(
        20,
        short_input_len=8,
        long_input_len=16,
        shared_input_len=12,
        shared_prefix_len=8,
        output_len=4,
    )
    labels = [request.workload for request in requests]
    assert labels.count("short") == 10
    assert labels.count("long") == 6
    assert labels.count("shared_prefix") == 4
    assert len(set(labels[:5])) == 3
    assert {len(request.prompt_tokens) for request in requests} == {8, 12, 16}


def test_mixed_workload_requires_a_complete_ten_request_cycle() -> None:
    with pytest.raises(ValueError, match="multiple of 10"):
        build_mixed_workload(11)
