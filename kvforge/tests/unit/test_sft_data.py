from __future__ import annotations

import torch

from kvforge.train.data import SFTExample, build_batch, encode_example


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 9

    def __call__(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        prefix = [1] if add_special_tokens else []
        return {"input_ids": prefix + [2 + ord(char) % 6 for char in text]}


def test_prompt_tokens_are_masked_from_sft_loss() -> None:
    encoded = encode_example(SFTExample("abc", "de"), TinyTokenizer(), max_seq_len=16)
    assert encoded["input_ids"] == [1, 3, 4, 5, 6, 7, 9]
    assert encoded["labels"][:4] == [-100] * 4
    assert encoded["labels"][4:] == [6, 7, 9]


def test_replicated_correctness_batch_is_rank_identical() -> None:
    examples = [SFTExample("a", "x"), SFTExample("b", "y")]
    kwargs = dict(
        examples=examples,
        tokenizer=TinyTokenizer(),
        step=0,
        micro_step=0,
        batch_size=1,
        max_seq_len=16,
        world_size=2,
        replicate_data=True,
        device=torch.device("cpu"),
    )
    rank0, _, _ = build_batch(rank=0, **kwargs)
    rank1, _, _ = build_batch(rank=1, **kwargs)
    assert torch.equal(rank0["input_ids"], rank1["input_ids"])
