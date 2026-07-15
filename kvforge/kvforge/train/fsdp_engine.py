"""Distributed context and composable PyTorch FSDP2 application."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import nn


@dataclass
class DistributedContext:
    mode: str
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    owns_process_group: bool = False

    @classmethod
    def create(cls, mode: str) -> "DistributedContext":
        if not torch.cuda.is_available():
            raise RuntimeError("M3 requires CUDA")
        if mode == "single":
            torch.cuda.set_device(0)
            return cls(mode, 0, 0, 1, torch.device("cuda", 0))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size != 2:
            raise RuntimeError(
                f"{mode} mode must be launched with torchrun --nproc-per-node=2"
            )
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        owns = False
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                device_id=torch.device("cuda", local_rank),
            )
            owns = True
        return cls(
            mode=mode,
            rank=dist.get_rank(),
            local_rank=local_rank,
            world_size=dist.get_world_size(),
            device=torch.device("cuda", local_rank),
            owns_process_group=owns,
        )

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.world_size > 1:
            dist.barrier()

    def mean(self, value: float) -> float:
        tensor = torch.tensor(value, dtype=torch.float64, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            tensor /= self.world_size
        return float(tensor.item())

    def total_int(self, value: int) -> int:
        tensor = torch.tensor(value, dtype=torch.int64, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return int(tensor.item())

    def close(self) -> None:
        if self.owns_process_group and dist.is_initialized():
            dist.destroy_process_group()


def apply_fsdp2(model: nn.Module, context: DistributedContext, bf16: bool) -> dict[str, Any]:
    if context.mode != "fsdp2":
        return {"enabled": False, "sharded_layers": 0}
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

    mesh = init_device_mesh("cuda", (context.world_size,))
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16 if bf16 else None,
        reduce_dtype=torch.float32 if bf16 else None,
        output_dtype=None,
    )
    layers = list(model.model.layers)
    for layer in layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
    if not isinstance(model, FSDPModule):
        raise RuntimeError("fully_shard did not produce an FSDPModule")
    return {
        "enabled": True,
        "api": "torch.distributed.fsdp.fully_shard (FSDP2)",
        "world_size": context.world_size,
        "sharded_layers": len(layers),
        "param_dtype": "bfloat16" if bf16 else "original",
        "reduce_dtype": "float32" if bf16 else "original",
    }


def apply_ddp(
    model: nn.Module,
    context: DistributedContext,
) -> tuple[nn.Module, dict[str, Any]]:
    if context.mode != "ddp":
        return model, {"enabled": False}
    from torch.nn.parallel import DistributedDataParallel

    wrapped = DistributedDataParallel(
        model,
        device_ids=[context.local_rank],
        output_device=context.local_rank,
        broadcast_buffers=False,
        find_unused_parameters=False,
        gradient_as_bucket_view=True,
    )
    return wrapped, {
        "enabled": True,
        "api": "torch.nn.parallel.DistributedDataParallel",
        "world_size": context.world_size,
        "broadcast_buffers": False,
        "find_unused_parameters": False,
        "gradient_as_bucket_view": True,
    }
