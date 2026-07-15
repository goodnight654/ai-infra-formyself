from __future__ import annotations

import torch
from torch import nn

from kvforge.train.checkpoint import (
    _only_trainable_model_state,
    load_checkpoint,
    save_checkpoint,
)
from kvforge.train.fsdp_engine import DistributedContext
from kvforge.train.lora import inject_lora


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


def test_native_adapter_checkpoint_restores_model_and_optimizer(tmp_path) -> None:
    model = nn.Sequential(nn.Linear(3, 3, bias=False))
    inject_lora(model, targets=["0"], rank=2, alpha=4, dropout=0)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.01,
    )
    loss = model(torch.randn(2, 3)).square().mean()
    loss.backward()
    optimizer.step()
    context = DistributedContext(
        mode="single",
        rank=0,
        local_rank=0,
        world_size=1,
        device=torch.device("cpu"),
    )
    metadata = save_checkpoint(
        path=tmp_path,
        model=model,
        optimizer=optimizer,
        step=1,
        context=context,
        adapter_only_native=True,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(10)
    audit = load_checkpoint(
        path=tmp_path,
        model=model,
        optimizer=optimizer,
        context=context,
        adapter_only_native=True,
    )
    assert metadata["storage_backend"].startswith("torch.save adapter-only")
    assert audit["hash_match"]
