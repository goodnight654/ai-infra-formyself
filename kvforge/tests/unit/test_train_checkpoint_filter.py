from __future__ import annotations

import torch
from torch import nn

from kvforge.train.checkpoint import _only_trainable_model_state


def test_ddp_wrapper_names_match_unwrapped_state_dict_keys() -> None:
    class DDPStyleWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.module = nn.Linear(3, 2, bias=False)

    model = DDPStyleWrapper()
    state = {"weight": torch.ones_like(model.module.weight)}
    filtered = _only_trainable_model_state(model, state)
    assert list(filtered) == ["weight"]
    assert torch.equal(filtered["weight"], state["weight"])
