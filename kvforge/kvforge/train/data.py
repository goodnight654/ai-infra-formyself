"""Dependency-light JSONL SFT dataset and deterministic batching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class SFTExample:
    prompt: str
    response: str


def load_sft_examples(path: Path) -> list[SFTExample]:
    examples: list[SFTExample] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        payload = json.loads(line)
        try:
            examples.append(SFTExample(str(payload["prompt"]), str(payload["response"])))
        except KeyError as exc:
            raise ValueError(f"line {line_number} is missing {exc.args[0]}") from exc
    if not examples:
        raise ValueError("SFT dataset is empty")
    return examples


def encode_example(example: SFTExample, tokenizer: Any, max_seq_len: int) -> dict[str, list[int]]:
    prompt_ids = tokenizer(example.prompt, add_special_tokens=True)["input_ids"]
    response_ids = tokenizer(example.response, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        response_ids = response_ids + [int(eos_id)]
    input_ids = (prompt_ids + response_ids)[:max_seq_len]
    prompt_length = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_length + input_ids[prompt_length:]
    if all(label == -100 for label in labels):
        raise ValueError("max_seq_len truncates the entire response")
    return {"input_ids": input_ids, "labels": labels}


def build_batch(
    examples: list[SFTExample],
    tokenizer: Any,
    *,
    step: int,
    micro_step: int,
    batch_size: int,
    max_seq_len: int,
    rank: int,
    world_size: int,
    replicate_data: bool,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int, int]:
    logical_micro_step = step * 1024 + micro_step
    if replicate_data:
        start = logical_micro_step * batch_size
    else:
        start = logical_micro_step * batch_size * world_size + rank * batch_size
    encoded = [
        encode_example(examples[(start + offset) % len(examples)], tokenizer, max_seq_len)
        for offset in range(batch_size)
    ]
    width = max(len(row["input_ids"]) for row in encoded)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    for row in encoded:
        padding = width - len(row["input_ids"])
        input_rows.append(row["input_ids"] + [int(pad_id)] * padding)
        label_rows.append(row["labels"] + [-100] * padding)
    inputs = torch.tensor(input_rows, dtype=torch.long, device=device)
    labels = torch.tensor(label_rows, dtype=torch.long, device=device)
    attention = inputs.ne(int(pad_id)).to(torch.long)
    local_tokens = int(attention.sum().item())
    unique_tokens = local_tokens if replicate_data else local_tokens * world_size
    return {
        "input_ids": inputs,
        "attention_mask": attention,
        "labels": labels,
    }, local_tokens, unique_tokens
