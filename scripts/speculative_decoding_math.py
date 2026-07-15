#!/usr/bin/env python3
"""Verify the core probability and speed formulas of speculative decoding."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence


def _distribution(values: Sequence[float], name: str) -> list[float]:
    result = [float(value) for value in values]
    if not result:
        raise ValueError(f"{name} must not be empty")
    if any(not math.isfinite(value) or value < 0 for value in result):
        raise ValueError(f"{name} must contain finite non-negative values")
    if not math.isclose(sum(result), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{name} must sum to 1")
    return result


def acceptance_probability(target: Sequence[float], draft: Sequence[float]) -> float:
    """Return sum_x min(target[x], draft[x]), the mean token acceptance rate."""
    target_values = _distribution(target, "target")
    draft_values = _distribution(draft, "draft")
    if len(target_values) != len(draft_values):
        raise ValueError("target and draft must have the same vocabulary size")
    return sum(min(p_value, q_value) for p_value, q_value in zip(target_values, draft_values))


def residual_distribution(target: Sequence[float], draft: Sequence[float]) -> list[float]:
    """Return norm(max(target - draft, 0)) after a rejected draft token.

    When the distributions are identical, rejection has probability zero and
    the mathematical residual is undefined. Returning the target distribution
    keeps this helper total without changing any reachable algorithm outcome.
    """
    target_values = _distribution(target, "target")
    draft_values = _distribution(draft, "draft")
    if len(target_values) != len(draft_values):
        raise ValueError("target and draft must have the same vocabulary size")
    positive = [max(p_value - q_value, 0.0) for p_value, q_value in zip(target_values, draft_values)]
    total = sum(positive)
    if math.isclose(total, 0.0, abs_tol=1e-15):
        return target_values
    return [value / total for value in positive]


def corrected_output_distribution(
    target: Sequence[float], draft: Sequence[float]
) -> list[float]:
    """Return the one-token distribution produced by exact rejection sampling."""
    target_values = _distribution(target, "target")
    draft_values = _distribution(draft, "draft")
    if len(target_values) != len(draft_values):
        raise ValueError("target and draft must have the same vocabulary size")
    overlap = [min(p_value, q_value) for p_value, q_value in zip(target_values, draft_values)]
    rejection_probability = 1.0 - sum(overlap)
    residual = residual_distribution(target_values, draft_values)
    return [
        accepted_mass + rejection_probability * replacement_mass
        for accepted_mass, replacement_mass in zip(overlap, residual)
    ]


def expected_tokens_per_round(acceptance_rate: float, draft_tokens: int) -> float:
    """Expected emitted tokens for gamma draft tokens under the i.i.d. model."""
    if not 0.0 <= acceptance_rate <= 1.0:
        raise ValueError("acceptance_rate must be in [0, 1]")
    if draft_tokens < 1:
        raise ValueError("draft_tokens must be positive")
    if math.isclose(acceptance_rate, 1.0):
        return float(draft_tokens + 1)
    return (1.0 - acceptance_rate ** (draft_tokens + 1)) / (1.0 - acceptance_rate)


def idealized_speedup(
    acceptance_rate: float, draft_tokens: int, draft_cost_ratio: float
) -> float:
    """Leviathan et al. idealized wall-time improvement factor.

    draft_cost_ratio is one draft-model step divided by one target-model
    decode step. The formula assumes one block verification costs one target
    step and therefore must not be presented as a measured service speedup.
    """
    if not math.isfinite(draft_cost_ratio) or draft_cost_ratio < 0:
        raise ValueError("draft_cost_ratio must be finite and non-negative")
    emitted = expected_tokens_per_round(acceptance_rate, draft_tokens)
    return emitted / (1.0 + draft_tokens * draft_cost_ratio)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance-rate", type=float, default=0.8)
    parser.add_argument("--draft-tokens", type=int, default=4)
    parser.add_argument(
        "--draft-cost-ratio",
        type=float,
        default=0.05,
        help="latency(draft one token) / latency(target one decode step)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = {
        "acceptance_rate": args.acceptance_rate,
        "draft_tokens": args.draft_tokens,
        "draft_cost_ratio": args.draft_cost_ratio,
        "expected_tokens_per_round": expected_tokens_per_round(
            args.acceptance_rate, args.draft_tokens
        ),
        "idealized_speedup": idealized_speedup(
            args.acceptance_rate, args.draft_tokens, args.draft_cost_ratio
        ),
        "warning": "analytical estimate, not a measured vLLM speedup",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
