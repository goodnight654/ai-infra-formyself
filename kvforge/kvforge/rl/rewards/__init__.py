"""Deterministic reward plugins used by the GRPO training loop."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Mapping


@dataclass(frozen=True)
class RewardInput:
    prompt: str
    completion: str
    reference: str


RewardPlugin = Callable[[RewardInput], float]

_ANSWER_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")


def extract_answer(text: str) -> str:
    """Extract an answer tag, falling back to the last numeric token."""

    tagged = _ANSWER_TAG.findall(text)
    if tagged:
        return tagged[-1].strip()
    numbers = _NUMBER.findall(text.replace(",", ""))
    return numbers[-1] if numbers else text.strip()


def exact_answer(value: RewardInput) -> float:
    return float(extract_answer(value.completion) == extract_answer(value.reference))


def strict_answer_format(value: RewardInput) -> float:
    return float(
        re.fullmatch(
            r"\s*<answer>\s*[^<>]+?\s*</answer>\s*",
            value.completion,
            flags=re.IGNORECASE | re.DOTALL,
        )
        is not None
    )


def numeric_proximity(value: RewardInput) -> float:
    """Give dense, bounded feedback while preserving exact-match as a plugin."""

    try:
        predicted = float(extract_answer(value.completion))
        target = float(extract_answer(value.reference))
    except ValueError:
        return 0.0
    return 1.0 / (1.0 + abs(predicted - target))


def concise_answer(value: RewardInput) -> float:
    """Reward short valid answers without making length the task objective."""

    length = len(value.completion.strip())
    if not length:
        return 0.0
    return max(0.0, 1.0 - max(0, length - 48) / 192.0)


PLUGINS: Mapping[str, RewardPlugin] = {
    "exact_answer": exact_answer,
    "strict_answer_format": strict_answer_format,
    "numeric_proximity": numeric_proximity,
    "concise_answer": concise_answer,
}


def score_completion(
    value: RewardInput,
    weights: Mapping[str, float],
) -> tuple[float, dict[str, float]]:
    components: dict[str, float] = {}
    for name, weight in weights.items():
        if name not in PLUGINS:
            raise KeyError(f"unknown reward plugin: {name}")
        components[name] = float(PLUGINS[name](value))
    total = sum(float(weights[name]) * score for name, score in components.items())
    return total, components


__all__ = [
    "PLUGINS",
    "RewardInput",
    "extract_answer",
    "score_completion",
]
