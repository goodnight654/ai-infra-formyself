"""Minimal auditable LoRA injection for Linear projection modules."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.adapters_enabled = True
        device = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(
                rank,
                base.in_features,
                dtype=torch.float32,
                device=device,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                base.out_features,
                rank,
                dtype=torch.float32,
                device=device,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        if not self.adapters_enabled:
            return base_output
        # Keep the optimizer-facing adapter parameters in FP32, but make the
        # wrapper safe when the frozen base and its activations are BF16.  The
        # explicit casts are also required by inference paths such as
        # ``model.generate()``, which do not necessarily run under autocast.
        adapter_inputs = self.dropout(inputs).to(self.lora_A.dtype)
        update = F.linear(F.linear(adapter_inputs, self.lora_A), self.lora_B)
        return base_output + update.to(base_output.dtype) * self.scaling

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        update = self.lora_B.to(torch.float32) @ self.lora_A.to(torch.float32)
        return (self.base.weight.to(torch.float32) + update * self.scaling).to(
            self.base.weight.dtype
        )


@dataclass(frozen=True)
class LoRAReport:
    replaced_modules: tuple[str, ...]
    total_parameters: int
    trainable_parameters: int
    trainable_fraction: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def inject_lora(
    model: nn.Module,
    *,
    targets: Iterable[str],
    rank: int,
    alpha: float,
    dropout: float,
) -> LoRAReport:
    targets = tuple(targets)
    for parameter in model.parameters():
        parameter.requires_grad = False
    replacements: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for module_name, module in model.named_modules():
        for child_name, child in module.named_children():
            full_name = f"{module_name}.{child_name}" if module_name else child_name
            if isinstance(child, nn.Linear) and child_name in targets:
                replacements.append((module, child_name, full_name, child))
    if not replacements:
        raise ValueError(f"no Linear module matched LoRA targets: {targets}")
    for parent, child_name, _full_name, child in replacements:
        setattr(
            parent,
            child_name,
            LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
        )
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return LoRAReport(
        replaced_modules=tuple(item[2] for item in replacements),
        total_parameters=total,
        trainable_parameters=trainable,
        trainable_fraction=trainable / total,
    )


def logical_parameter_name(name: str) -> str:
    """Remove execution-wrapper prefixes from a logical model parameter name."""

    while name.startswith(("module.", "_orig_mod.")):
        name = name.split(".", maxsplit=1)[1]
    return name


def trainable_parameter_hash(model: nn.Module) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if not parameter.requires_grad:
            continue
        digest.update(logical_parameter_name(name).encode("utf-8"))
        tensor = parameter.detach()
        if hasattr(tensor, "full_tensor"):
            tensor = tensor.full_tensor()
        digest.update(tensor.float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class LoRAEnabled:
    """Temporarily toggle every KVForge LoRA adapter in a model."""

    def __init__(self, model: nn.Module, enabled: bool) -> None:
        self.modules = [module for module in model.modules() if isinstance(module, LoRALinear)]
        self.enabled = enabled
        self.previous: list[bool] = []

    def __enter__(self) -> "LoRAEnabled":
        self.previous = [module.adapters_enabled for module in self.modules]
        for module in self.modules:
            module.adapters_enabled = self.enabled
        return self

    def __exit__(self, *exc_info: object) -> None:
        for module, enabled in zip(self.modules, self.previous):
            module.adapters_enabled = enabled
