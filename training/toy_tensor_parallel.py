#!/usr/bin/env python3
"""Educational tensor-parallel GPT with autograd-aware collectives."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    from training.mini_gpt_train import (
        MODEL_PRESETS,
        ModelConfig,
        autocast_context,
        make_grad_scaler,
        optimizer_state_bytes,
        synthetic_batches,
    )
except ModuleNotFoundError:
    from mini_gpt_train import (
        MODEL_PRESETS,
        ModelConfig,
        autocast_context,
        make_grad_scaler,
        optimizer_state_bytes,
        synthetic_batches,
    )


class _CopyToTensorParallel(torch.autograd.Function):
    """Identity in forward; sum input gradients from all TP shards in backward."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group) -> torch.Tensor:
        ctx.group = group
        return tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_input = grad_output.contiguous()
        dist.all_reduce(grad_input, group=ctx.group)
        return grad_input, None


class _ReduceFromTensorParallel(torch.autograd.Function):
    """Sum partial outputs in forward; identity in backward."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group) -> torch.Tensor:
        output = tensor.clone()
        dist.all_reduce(output, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def partition_range(total_size: int, rank: int, world_size: int) -> tuple[int, int]:
    if total_size % world_size != 0:
        raise ValueError(f"dimension {total_size} must be divisible by TP world size {world_size}")
    shard = total_size // world_size
    return rank * shard, (rank + 1) * shard


def mark_sharded(parameter: nn.Parameter) -> nn.Parameter:
    parameter._tp_sharded = True  # type: ignore[attr-defined]
    return parameter


class ColumnParallelLinear(nn.Module):
    """Shard output features; backward all-reduces the replicated input gradient."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int,
        world_size: int,
        group,
        bias: bool = True,
    ) -> None:
        super().__init__()
        start, end = partition_range(out_features, rank, world_size)
        full_weight = torch.empty(out_features, in_features)
        nn.init.normal_(full_weight, mean=0.0, std=0.02)
        self.weight = mark_sharded(nn.Parameter(full_weight[start:end].clone()))
        if bias:
            full_bias = torch.zeros(out_features)
            self.bias = mark_sharded(nn.Parameter(full_bias[start:end].clone()))
        else:
            self.register_parameter("bias", None)
        self.group = group
        self.world_size = world_size

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world_size > 1:
            tensor = _CopyToTensorParallel.apply(tensor, self.group)
        return F.linear(tensor, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """Shard input features; forward all-reduces partial output sums."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int,
        world_size: int,
        group,
        bias: bool = True,
    ) -> None:
        super().__init__()
        start, end = partition_range(in_features, rank, world_size)
        full_weight = torch.empty(out_features, in_features)
        nn.init.normal_(full_weight, mean=0.0, std=0.02)
        self.weight = mark_sharded(nn.Parameter(full_weight[:, start:end].clone()))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.group = group
        self.world_size = world_size

    def forward(self, local_tensor: torch.Tensor) -> torch.Tensor:
        partial = F.linear(local_tensor, self.weight, None)
        if self.world_size > 1:
            partial = _ReduceFromTensorParallel.apply(partial, self.group)
        if self.bias is not None:
            partial = partial + self.bias
        return partial


class TensorParallelAttention(nn.Module):
    def __init__(self, config: ModelConfig, rank: int, world_size: int, group) -> None:
        super().__init__()
        if config.n_head % world_size != 0:
            raise ValueError("n_head must be divisible by TP world size")
        self.local_heads = config.n_head // world_size
        self.head_dim = config.n_embd // config.n_head
        self.local_dim = self.local_heads * self.head_dim
        kwargs = dict(rank=rank, world_size=world_size, group=group)
        self.q = ColumnParallelLinear(config.n_embd, config.n_embd, **kwargs)
        self.k = ColumnParallelLinear(config.n_embd, config.n_embd, **kwargs)
        self.v = ColumnParallelLinear(config.n_embd, config.n_embd, **kwargs)
        self.proj = RowParallelLinear(config.n_embd, config.n_embd, **kwargs)
        self.dropout = config.dropout

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = tensor.shape

        def heads(projection: ColumnParallelLinear) -> torch.Tensor:
            value = projection(tensor)
            return value.view(batch, seq_len, self.local_heads, self.head_dim).transpose(1, 2)

        q, k, v = heads(self.q), heads(self.k), heads(self.v)
        local_attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        local_attention = local_attention.transpose(1, 2).contiguous().view(
            batch, seq_len, self.local_dim
        )
        return self.proj(local_attention)


class TensorParallelMLP(nn.Module):
    def __init__(self, config: ModelConfig, rank: int, world_size: int, group) -> None:
        super().__init__()
        kwargs = dict(rank=rank, world_size=world_size, group=group)
        self.up = ColumnParallelLinear(config.n_embd, 4 * config.n_embd, **kwargs)
        self.down = RowParallelLinear(4 * config.n_embd, config.n_embd, **kwargs)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.gelu(self.up(tensor), approximate="tanh")))


class TensorParallelBlock(nn.Module):
    def __init__(self, config: ModelConfig, rank: int, world_size: int, group) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = TensorParallelAttention(config, rank, world_size, group)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = TensorParallelMLP(config, rank, world_size, group)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor + self.attn(self.ln1(tensor))
        return tensor + self.mlp(self.ln2(tensor))


class TensorParallelGPT(nn.Module):
    def __init__(self, config: ModelConfig, rank: int, world_size: int, group) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.seq_len, config.n_embd)
        self.blocks = nn.ModuleList(
            TensorParallelBlock(config, rank, world_size, group)
            for _ in range(config.n_layer)
        )
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self._init_replicated_weights()

    def _init_replicated_weights(self) -> None:
        # Sharded linear layers initialized themselves from full logical weights.
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        seq_len = tokens.size(1)
        positions = torch.arange(seq_len, device=tokens.device)
        tensor = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            tensor = block(tensor)
        logits = self.lm_head(self.final_norm(tensor))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def parameter_counts(model: nn.Module, world_size: int) -> tuple[int, int]:
    local = 0
    logical = 0
    seen: set[int] = set()
    for parameter in model.parameters():
        storage_id = parameter.untyped_storage().data_ptr()
        if storage_id in seen:
            continue
        seen.add(storage_id)
        local += parameter.numel()
        multiplier = world_size if getattr(parameter, "_tp_sharded", False) else 1
        logical += parameter.numel() * multiplier
    return local, logical


def reduce_value(value: float, device: torch.device, op: dist.ReduceOp) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=op)
    return float(tensor.item())


def run(args: argparse.Namespace) -> dict[str, Any] | None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=args.dist_timeout_sec))
    try:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        config = ModelConfig(
            vocab_size=args.vocab_size,
            seq_len=args.seq_len,
            dropout=args.dropout,
            **MODEL_PRESETS[args.model_size],
        )
        model = TensorParallelGPT(config, rank, world_size, dist.group.WORLD).to(device)
        local_parameters, logical_parameters = parameter_counts(model, world_size)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        scaler = make_grad_scaler(device, args.precision)

        # TP ranks must see the same input; unlike DP, batch is not rank-sharded.
        torch.manual_seed(args.seed + 1000)
        torch.cuda.manual_seed(args.seed + 1000)
        batches = synthetic_batches(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
            device=device,
        )
        verify_inputs, verify_targets = next(batches)
        model.eval()
        with torch.no_grad(), autocast_context(device, args.precision):
            verify_logits, verify_loss = model(verify_inputs, verify_targets)
        assert verify_loss is not None
        initial_checksum = float(verify_logits.float().sum())
        initial_loss = float(verify_loss)
        model.train()

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()
        optimizer.zero_grad(set_to_none=True)
        step_times: list[float] = []
        final_loss = initial_loss
        for step in range(args.max_steps):
            inputs, targets = next(batches)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            with autocast_context(device, args.precision):
                _, loss = model(inputs, targets)
                assert loss is not None
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            final_loss = float(loss.detach())
            if step >= args.warmup_steps:
                step_times.append(elapsed)
            if args.log_interval > 0 and rank == 0 and (
                step == 0 or (step + 1) % args.log_interval == 0
            ):
                print(
                    f"rank=0 tp={world_size} step={step + 1}/{args.max_steps} "
                    f"loss={final_loss:.6f} step_ms={elapsed * 1000:.3f}",
                    flush=True,
                )

        max_avg_step = reduce_value(
            sum(step_times) / len(step_times), device, dist.ReduceOp.MAX
        )
        mean_final_loss = reduce_value(final_loss, device, dist.ReduceOp.SUM) / world_size
        max_peak_allocated = int(
            reduce_value(float(torch.cuda.max_memory_allocated(device)), device, dist.ReduceOp.MAX)
        )
        max_peak_reserved = int(
            reduce_value(float(torch.cuda.max_memory_reserved(device)), device, dist.ReduceOp.MAX)
        )
        max_optimizer_bytes = int(
            reduce_value(float(optimizer_state_bytes(optimizer)), device, dist.ReduceOp.MAX)
        )
        checksum_min = reduce_value(initial_checksum, device, dist.ReduceOp.MIN)
        checksum_max = reduce_value(initial_checksum, device, dist.ReduceOp.MAX)
        metrics: dict[str, Any] = {
            "status": "ok",
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "hostname": platform.node(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device),
            "tp_size": world_size,
            "model_size": args.model_size,
            "model_config": asdict(config),
            "precision": args.precision,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "max_steps": args.max_steps,
            "logical_parameter_count": logical_parameters,
            "local_parameter_count_max_rank": int(
                reduce_value(float(local_parameters), device, dist.ReduceOp.MAX)
            ),
            "initial_loss": reduce_value(initial_loss, device, dist.ReduceOp.SUM) / world_size,
            "initial_logits_checksum": (checksum_min + checksum_max) / 2,
            "rank_checksum_spread": checksum_max - checksum_min,
            "final_loss": mean_final_loss,
            "avg_step_ms": max_avg_step * 1000,
            "tokens_per_second": args.batch_size * args.seq_len / max_avg_step,
            "peak_allocated_bytes_max_rank": max_peak_allocated,
            "peak_reserved_bytes_max_rank": max_peak_reserved,
            "optimizer_state_bytes_max_rank": max_optimizer_bytes,
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE", ""),
            "seed": args.seed,
        }
        if rank == 0:
            if args.metrics_json:
                output = Path(args.metrics_json)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print("METRICS_JSON=" + json.dumps(metrics, sort_keys=True), flush=True)
            return metrics
        return None
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--model-size", choices=tuple(MODEL_PRESETS), default="tiny")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=210)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.0)
    # A correct TP global norm must de-duplicate replicated parameters and sum
    # sharded norms across ranks. Keep clipping disabled in this focused lab.
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--dist-timeout-sec", type=int, default=120)
    parser.add_argument("--metrics-json", default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_steps <= 0 or args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        raise ValueError("require max_steps > 0 and 0 <= warmup_steps < max_steps")
    run(args)


if __name__ == "__main__":
    main()
