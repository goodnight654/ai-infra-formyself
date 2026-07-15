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

