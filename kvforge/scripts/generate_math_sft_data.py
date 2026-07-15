#!/usr/bin/env python3
"""Generate a deterministic, inspectable arithmetic SFT dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_examples(count: int) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    operations = ("add", "subtract", "multiply")
    for index in range(count):
        operation = operations[index % len(operations)]
        a = 2 + (index * 7) % 41
        b = 1 + (index * 11) % 19
        if operation == "add":
            expression = f"{a} + {b}"
            answer = a + b
            reasoning = f"Adding {a} and {b} gives {answer}."
        elif operation == "subtract":
            high, low = max(a, b), min(a, b)
            expression = f"{high} - {low}"
            answer = high - low
            reasoning = f"Subtracting {low} from {high} gives {answer}."
        else:
            small_a = 2 + a % 11
            small_b = 2 + b % 9
            expression = f"{small_a} * {small_b}"
            answer = small_a * small_b
            reasoning = f"Multiplying {small_a} by {small_b} gives {answer}."
        examples.append(
            {
                "id": f"math-{index:04d}",
                "prompt": (
                    "Solve the arithmetic problem. Show one short reasoning sentence, "
                    "then put only the integer inside <answer> tags.\n"
                    f"Problem: {expression}\nResponse:"
                ),
                "response": f" <reasoning>{reasoning}</reasoning>\n<answer>{answer}</answer>",
                "answer": answer,
                "operation": operation,
            }
        )
    return examples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/sft/math_train.jsonl"))
    parser.add_argument("--count", type=int, default=96)
    args = parser.parse_args()
    if args.count <= 0:
        raise ValueError("count must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = build_examples(args.count)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} examples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
