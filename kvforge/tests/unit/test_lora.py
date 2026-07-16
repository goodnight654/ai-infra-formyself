from __future__ import annotations

import torch
import pytest
from torch import nn

from kvforge.train.lora import (
    LoRALinear,
    inject_lora,
    logical_parameter_name,
    trainable_parameter_hash,
)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.other = nn.Linear(4, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.other(self.q_proj(inputs))


def test_lora_injection_starts_as_exact_base_and_freezes_other_weights() -> None:
    torch.manual_seed(7)
    model = TinyModel()
    inputs = torch.randn(2, 4)
    expected = model(inputs).detach()
    report = inject_lora(
        model,
        targets=["q_proj"],
        rank=2,
        alpha=4,
        dropout=0,
    )
    assert isinstance(model.q_proj, LoRALinear)
    assert torch.equal(model(inputs), expected)
    assert report.trainable_parameters == 16
    assert all(
        "lora_" in name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )


def test_trainable_hash_changes_after_adapter_update() -> None:
    model = TinyModel()
    inject_lora(model, targets=["q_proj"], rank=2, alpha=4, dropout=0)
    first = trainable_parameter_hash(model)
    with torch.no_grad():
        model.q_proj.lora_B.add_(1)
    assert trainable_parameter_hash(model) != first


def test_fp32_lora_adapters_accept_bfloat16_base_activations_without_autocast() -> None:
    torch.manual_seed(11)
    base = nn.Linear(4, 4).to(dtype=torch.bfloat16)
    inputs = torch.randn(3, 4, dtype=torch.bfloat16)
    expected = base(inputs).detach()
    wrapped = LoRALinear(base, rank=2, alpha=4, dropout=0)

    initial = wrapped(inputs)
    assert torch.equal(initial, expected)
    assert initial.dtype == torch.bfloat16
    assert wrapped.lora_A.dtype == torch.float32
    assert wrapped.lora_B.dtype == torch.float32

    with torch.no_grad():
        wrapped.lora_B.fill_(0.125)
    loss = wrapped(inputs).float().square().mean()
    loss.backward()
    assert wrapped.lora_A.grad is not None
    assert wrapped.lora_A.grad.dtype == torch.float32
    assert wrapped.lora_B.grad is not None
    assert wrapped.lora_B.grad.dtype == torch.float32


def test_trainable_hash_ignores_transparent_wrapper_prefixes() -> None:
    base = nn.Linear(4, 3, bias=False)
    base.weight.requires_grad = True

    class Wrapper(nn.Module):
        def __init__(self, name: str, module: nn.Module) -> None:
            super().__init__()
            setattr(self, name, module)

    direct_hash = trainable_parameter_hash(base)
    ddp_like = Wrapper("module", base)
    assert trainable_parameter_hash(ddp_like) == direct_hash
    compiled_like = Wrapper("_orig_mod", ddp_like)
    assert trainable_parameter_hash(compiled_like) == direct_hash
    assert logical_parameter_name("_orig_mod.module.weight") == "weight"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_lora_parameters_follow_preplaced_base_device() -> None:
    base = nn.Linear(4, 4).to("cuda:0")
    wrapped = LoRALinear(base, rank=2, alpha=4, dropout=0)
    assert wrapped.lora_A.device == base.weight.device
    assert wrapped.lora_B.device == base.weight.device
    output = wrapped(torch.randn(2, 4, device="cuda:0"))
    assert output.device.type == "cuda"
