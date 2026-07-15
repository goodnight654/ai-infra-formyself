"""Deterministic synthetic serving workloads."""

from __future__ import annotations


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
