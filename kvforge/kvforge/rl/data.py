"""Small JSONL prompt/reference dataset for deterministic GRPO experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RLExample:
    prompt: str
    reference: str


def load_rl_examples(path: Path) -> list[RLExample]:
    examples: list[RLExample] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        payload = json.loads(line)
        try:
            examples.append(RLExample(str(payload["prompt"]), str(payload["reference"])))
        except KeyError as exc:
            raise ValueError(f"line {line_number} is missing {exc.args[0]}") from exc
    if not examples:
        raise ValueError("RL dataset is empty")
    return examples


def examples_for_step(examples: list[RLExample], step: int, count: int) -> list[RLExample]:
    start = step * count
    return [examples[(start + offset) % len(examples)] for offset in range(count)]
