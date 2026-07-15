"""Distributed-checkpoint save/load with trainer-state audit metadata."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.optim import Optimizer
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)

from kvforge.train.fsdp_engine import DistributedContext
from kvforge.train.lora import logical_parameter_name, trainable_parameter_hash


_OPTIONS = StateDictOptions(ignore_frozen_params=True, strict=False)


def _only_trainable_model_state(
    model: nn.Module,
    model_state: dict[str, Any],
) -> dict[str, Any]:
    trainable_names = {
        logical_parameter_name(name)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    # Some tied frozen weights (notably Qwen lm_head/embed_tokens) are retained
    # by PyTorch's ignore_frozen_params path. Filter against the actual optimizer
    # parameter set so adapter-only checkpoints stay adapter-only.
    return {
        name: value
        for name, value in model_state.items()
        if logical_parameter_name(name) in trainable_names
    }


def save_checkpoint(
    *,
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    step: int,
    context: DistributedContext,
    extra: dict[str, Any] | None = None,
    adapter_only_native: bool = False,
) -> dict[str, Any]:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    context.barrier()
    started = time.perf_counter()
    parameter_hash = trainable_parameter_hash(model)
    if adapter_only_native:
        if context.world_size != 1:
            raise ValueError("native adapter checkpoint currently requires world_size=1")
        model_state = {
            logical_parameter_name(name): parameter.detach().cpu()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        torch.save(
            {"model": model_state, "optimizer": optimizer.state_dict()},
            path / "adapter_optimizer.pt",
        )
        storage_backend = "torch.save adapter-only (bitsandbytes-compatible)"
    else:
        model_state, optimizer_state = get_state_dict(
            model,
            optimizer,
            options=_OPTIONS,
        )
        model_state = _only_trainable_model_state(model, model_state)
        dcp.save(
            {"model": model_state, "optimizer": optimizer_state},
            checkpoint_id=str(path / "distributed"),
        )
        storage_backend = "torch.distributed.checkpoint"
    elapsed = time.perf_counter() - started
    checkpoint_bytes = sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file()
    )
    metadata = {
        "schema_version": 1,
        "step": step,
        "world_size": context.world_size,
        "mode": context.mode,
        "trainable_parameter_hash": parameter_hash,
        "save_time_s": elapsed,
        "checkpoint_bytes": checkpoint_bytes,
        "state_scope": "trainable parameters plus optimizer; frozen base weights come from model_path",
        "storage_backend": storage_backend,
        **(extra or {}),
    }
    if context.is_primary:
        (path / "trainer_state.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    context.barrier()
    return metadata


def load_checkpoint(
    *,
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    context: DistributedContext,
    adapter_only_native: bool = False,
) -> dict[str, Any]:
    path = Path(path)
    metadata_path = path / "trainer_state.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing checkpoint metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    context.barrier()
    started = time.perf_counter()
    if adapter_only_native:
        payload = torch.load(
            path / "adapter_optimizer.pt",
            map_location="cpu",
            weights_only=True,
        )
        parameters = {
            logical_parameter_name(name): parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if set(payload["model"]) != set(parameters):
            raise RuntimeError("native adapter checkpoint parameter names do not match")
        with torch.no_grad():
            for name, saved in payload["model"].items():
                parameters[name].copy_(
                    saved.to(
                        device=parameters[name].device,
                        dtype=parameters[name].dtype,
                    )
                )
        optimizer.load_state_dict(payload["optimizer"])
    else:
        model_state, optimizer_state = get_state_dict(
            model,
            optimizer,
            options=_OPTIONS,
        )
        model_state = _only_trainable_model_state(model, model_state)
        dcp.load(
            {"model": model_state, "optimizer": optimizer_state},
            checkpoint_id=str(path / "distributed"),
        )
        set_state_dict(
            model,
            optimizer,
            model_state_dict=model_state,
            optim_state_dict=optimizer_state,
            options=_OPTIONS,
        )
    elapsed = time.perf_counter() - started
    restored_hash = trainable_parameter_hash(model)
    context.barrier()
    return {
        **metadata,
        "load_time_s": elapsed,
        "restored_trainable_parameter_hash": restored_hash,
        "hash_match": restored_hash == metadata["trainable_parameter_hash"],
    }
