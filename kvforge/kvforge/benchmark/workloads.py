"""Deterministic synthetic serving workloads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchmarkRequest:
    workload: str
    prompt_tokens: tuple[int, ...]
    output_len: int
    metadata: dict[str, Any] = field(default_factory=dict)


def exact_token_prompt(input_len: int, token_id: int) -> list[int]:
    if input_len <= 0:
        raise ValueError("input_len must be positive")
    if token_id < 0:
        raise ValueError("token_id must be non-negative")
    return [token_id] * input_len


def prompt_token_id(base_token_id: int, request_index: int, unique: bool) -> int:
    return base_token_id + request_index if unique else base_token_id


def shared_prefix_prompt(
    *,
    input_len: int,
    shared_prefix_len: int,
    prefix_token_id: int,
    suffix_token_id: int,
) -> list[int]:
    if not 0 < shared_prefix_len < input_len:
        raise ValueError("shared_prefix_len must be between 0 and input_len")
    return [prefix_token_id] * shared_prefix_len + [suffix_token_id] * (
        input_len - shared_prefix_len
    )


def build_prompt_tokens(
    *,
    input_len: int,
    base_token_id: int,
    request_index: int,
    unique: bool,
    pattern: str,
    shared_prefix_len: int = 0,
    prefix_groups: int = 1,
) -> list[int]:
    if pattern == "exact":
        return exact_token_prompt(
            input_len,
            prompt_token_id(base_token_id, request_index, unique),
        )
    if pattern != "shared_prefix":
        raise ValueError(f"unsupported prompt pattern: {pattern}")
    if prefix_groups <= 0:
        raise ValueError("prefix_groups must be positive")
    group = request_index % prefix_groups
    return shared_prefix_prompt(
        input_len=input_len,
        shared_prefix_len=shared_prefix_len,
        prefix_token_id=base_token_id + group,
        suffix_token_id=base_token_id + prefix_groups + 1 + request_index,
    )


def build_mixed_workload(
    requests: int,
    *,
    short_input_len: int = 128,
    long_input_len: int = 8192,
    shared_input_len: int = 2304,
    shared_prefix_len: int = 2048,
    output_len: int = 128,
) -> list[BenchmarkRequest]:
    """Build deterministic W5 traffic: 50% short, 30% long, 20% shared-prefix."""

    if requests < 10 or requests % 10:
        raise ValueError("mixed workload request count must be a positive multiple of 10")
    if not 0 < shared_prefix_len < shared_input_len:
        raise ValueError("shared_prefix_len must be between 0 and shared_input_len")
    if min(short_input_len, long_input_len, output_len) <= 0:
        raise ValueError("mixed workload lengths must be positive")

    output: list[BenchmarkRequest] = []
    groups = requests // 10
    for group in range(groups):
        cycle: list[BenchmarkRequest] = []
        for offset in range(5):
            index = group * 5 + offset
            cycle.append(
                BenchmarkRequest(
                    "short",
                    tuple(exact_token_prompt(short_input_len, 1000 + index)),
                    output_len,
                )
            )
        for offset in range(3):
            index = group * 3 + offset
            cycle.append(
                BenchmarkRequest(
                    "long",
                    tuple(exact_token_prompt(long_input_len, 3000 + index)),
                    output_len,
                )
            )
        for offset in range(2):
            index = group * 2 + offset
            cycle.append(
                BenchmarkRequest(
                    "shared_prefix",
                    tuple(
                        shared_prefix_prompt(
                            input_len=shared_input_len,
                            shared_prefix_len=shared_prefix_len,
                            prefix_token_id=5000,
                            suffix_token_id=6000 + index,
                        )
                    ),
                    output_len,
                )
            )
        # Interleave request classes so the scheduler sees an actual mixture.
        order = (0, 5, 1, 8, 2, 6, 3, 9, 4, 7)
        output.extend(cycle[index] for index in order)
    return output


def build_shared_ratio_workload(
    *,
    requests: int,
    shared_prefix_len: int,
    suffix_len: int,
    sharing_ratio: float,
    output_len: int = 128,
    base_token_id: int = 1000,
) -> list[BenchmarkRequest]:
    """Build W3 with an exact request-level shared-prefix ratio.

    ``sharing_ratio`` means exactly that fraction of requests use one common
    prefix.  Every remaining request receives its own disjoint prefix.  This is
    intentionally different from changing the prefix *length*: W3 controls the
    two variables independently.
    """

    if requests <= 0:
        raise ValueError("requests must be positive")
    if shared_prefix_len <= 0 or suffix_len <= 0 or output_len <= 0:
        raise ValueError("W3 token lengths must be positive")
    if not 0 < sharing_ratio <= 1:
        raise ValueError("sharing_ratio must be in (0, 1]")
    shared_requests_float = requests * sharing_ratio
    shared_requests = int(round(shared_requests_float))
    if abs(shared_requests - shared_requests_float) > 1e-9:
        raise ValueError("requests * sharing_ratio must be an integer")
    if shared_requests < 2 and sharing_ratio < 1:
        raise ValueError("a shared subset must contain at least two requests")

    output: list[BenchmarkRequest] = []
    input_len = shared_prefix_len + suffix_len
    for index in range(requests):
        is_shared_member = index < shared_requests
        prefix_token_id = (
            base_token_id
            if is_shared_member
            else base_token_id + 1 + index
        )
        suffix_token_id = base_token_id + requests + 100 + index
        output.append(
            BenchmarkRequest(
                workload="w3_shared_prefix" if is_shared_member else "w3_unique_prefix",
                prompt_tokens=tuple(
                    shared_prefix_prompt(
                        input_len=input_len,
                        shared_prefix_len=shared_prefix_len,
                        prefix_token_id=prefix_token_id,
                        suffix_token_id=suffix_token_id,
                    )
                ),
                output_len=output_len,
                metadata={
                    "request_index": index,
                    "shared_member": is_shared_member,
                    "shared_prefix_len": shared_prefix_len,
                    "suffix_len": suffix_len,
                    "sharing_ratio": sharing_ratio,
                    "shared_request_count": shared_requests,
                    "prefix_identity": "shared" if is_shared_member else f"unique-{index}",
                },
            )
        )
    return output
