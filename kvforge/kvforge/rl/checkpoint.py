"""Atomic adapter-only GRPO checkpoints with resume hash validation."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from kvforge.train.lora import trainable_parameter_hash


def _adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def save_rl_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    step: int,
    policy_state: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    parameter_hash = trainable_parameter_hash(model)
    payload = {
        "schema_version": 1,
        "step": step,
        "adapter_state": _adapter_state(model),
        "optimizer_state": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
        "policy_state": policy_state,
    }
    temporary = path / "checkpoint.pt.tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path / "checkpoint.pt")
    metadata = {
        "schema_version": 1,
        "step": step,
        "trainable_parameter_hash": parameter_hash,
        "checkpoint_bytes": (path / "checkpoint.pt").stat().st_size,
        "save_time_s": time.perf_counter() - started,
        "policy_state": policy_state,
        **(extra or {}),
    }
    metadata_tmp = path / "trainer_state.json.tmp"
    metadata_tmp.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(metadata_tmp, path / "trainer_state.json")
    return metadata


def load_rl_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
) -> dict[str, Any]:
    path = Path(path)
    metadata = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    started = time.perf_counter()
    payload = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)
    named = dict(model.named_parameters())
    missing = sorted(set(payload["adapter_state"]) - set(named))
    if missing:
        raise ValueError(f"checkpoint parameters are absent from model: {missing}")
    with torch.no_grad():
        for name, value in payload["adapter_state"].items():
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))
    optimizer.load_state_dict(payload["optimizer_state"])
    torch.set_rng_state(payload["torch_rng_state"])
    torch.cuda.set_rng_state_all(payload["cuda_rng_state"])
    restored_hash = trainable_parameter_hash(model)
    return {
        **metadata,
        "load_time_s": time.perf_counter() - started,
        "restored_trainable_parameter_hash": restored_hash,
        "hash_match": restored_hash == metadata["trainable_parameter_hash"],
        "policy_state": payload["policy_state"],
    }
