from __future__ import annotations

import pytest

from kvforge.benchmark.workloads import (
    build_mixed_workload,
    build_shared_ratio_workload,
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


@pytest.mark.parametrize(
    ("ratio", "expected_shared"),
    [(0.25, 2), (0.50, 4), (0.75, 6), (1.00, 8)],
)
def test_w3_builder_controls_exact_request_sharing_ratio(
    ratio: float, expected_shared: int
) -> None:
    rows = build_shared_ratio_workload(
        requests=8,
        shared_prefix_len=16,
        suffix_len=4,
        sharing_ratio=ratio,
        output_len=8,
    )
    assert len(rows) == 8
    assert sum(bool(row.metadata["shared_member"]) for row in rows) == expected_shared
    assert all(len(row.prompt_tokens) == 20 for row in rows)
    shared = [row for row in rows if row.metadata["shared_member"]]
    assert len({row.prompt_tokens[:16] for row in shared}) == 1
    unique = [row for row in rows if not row.metadata["shared_member"]]
    assert len({row.prompt_tokens[:16] for row in unique}) == len(unique)
    assert len({row.prompt_tokens[16:] for row in rows}) == len(rows)


def test_w3_builder_rejects_fractional_shared_request_count() -> None:
    with pytest.raises(ValueError, match="must be an integer"):
        build_shared_ratio_workload(
            requests=7,
            shared_prefix_len=16,
            suffix_len=4,
            sharing_ratio=0.50,
        )
