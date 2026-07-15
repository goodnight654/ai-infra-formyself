from __future__ import annotations

import torch
from torch import nn

from kvforge.train.checkpoint import _only_trainable_model_state


def test_adapter_checkpoint_filters_tied_frozen_weight() -> None:
    model = nn.Module()
    model.adapter = nn.Parameter(torch.ones(2), requires_grad=True)
    model.frozen = nn.Parameter(torch.ones(4), requires_grad=False)
    state = {
        "adapter": torch.zeros(2),
        "frozen": torch.zeros(4),
        "unexpected_tied_alias": torch.zeros(4),
    }
    assert set(_only_trainable_model_state(model, state)) == {"adapter"}
