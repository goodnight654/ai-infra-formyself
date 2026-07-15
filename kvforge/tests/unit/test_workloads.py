from __future__ import annotations

import pytest

from kvforge.benchmark.workloads import exact_token_prompt, prompt_token_id


def test_exact_token_prompt_has_requested_length() -> None:
    assert exact_token_prompt(4, 100) == [100, 100, 100, 100]
    assert prompt_token_id(100, 3, unique=True) == 103
    assert prompt_token_id(100, 3, unique=False) == 100


def test_invalid_prompt_length_is_rejected() -> None:
    with pytest.raises(ValueError):
        exact_token_prompt(0, 100)

