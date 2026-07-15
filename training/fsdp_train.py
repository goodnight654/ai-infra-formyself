#!/usr/bin/env python3
"""FSDP full-shard Mini GPT training, memory measurement, and DCP checkpoint lab."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

try:
    from training.mini_gpt_train import (
        MODEL_PRESETS,
        Block,
        MiniGPT,
        ModelConfig,
        autocast_context,
        make_grad_scaler,
        optimizer_state_bytes,
        synthetic_batches,
    )
except ModuleNotFoundError:
    from mini_gpt_train import (
        MODEL_PRESETS,
        Block,
        MiniGPT,
        ModelConfig,
        autocast_context,
        make_grad_scaler,
        optimizer_state_bytes,
        synthetic_batches,
    )


def zero_stage_components(stage: int) -> tuple[bool, bool, bool]:
    """Return (optimizer_sharded, gradients_sharded, parameters_sharded)."""
    if stage not in (1, 2, 3):
        raise ValueError("ZeRO stage must be 1, 2, or 3")
    return True, stage >= 2, stage >= 3


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def reduce_value(value: float, device: torch.device, op: dist.ReduceOp) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=op)
    return float(tensor.item())


def save_sharded_checkpoint(
    path: Path,
    model: FSDP,
    optimizer: torch.optim.Optimizer,
    completed_steps: int,
    rank: int,
) -> int:
    if rank == 0 and path.exists():
        shutil.rmtree(path)
    dist.barrier()
    options = StateDictOptions(full_state_dict=False, cpu_offload=True)
    model_state, optimizer_state = get_state_dict(model, optimizer, options=options)
    state: dict[str, Any] = {
        "model": model_state,
        "optimizer": optimizer_state,
        "completed_steps": torch.tensor(completed_steps, dtype=torch.int64),
    }
    dcp.save(state, checkpoint_id=path)
    dist.barrier()
    size = directory_size(path) if rank == 0 else 0
    size_tensor = torch.tensor(size, dtype=torch.int64, device=torch.cuda.current_device())
    dist.broadcast(size_tensor, src=0)
    return int(size_tensor.item())


def load_sharded_checkpoint(
    path: Path,
    model: FSDP,
    optimizer: torch.optim.Optimizer,
) -> int:
    options = StateDictOptions(full_state_dict=False, cpu_offload=True)
    model_state, optimizer_state = get_state_dict(model, optimizer, options=options)
    state: dict[str, Any] = {
        "model": model_state,
        "optimizer": optimizer_state,
        "completed_steps": torch.tensor(0, dtype=torch.int64),
    }
    dcp.load(state, checkpoint_id=path)
    set_state_dict(
        model,
        optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optimizer"],
        options=options,
    )
    return int(state["completed_steps"].item())


def run(args: argparse.Namespace) -> dict[str, Any] | None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 2:
        raise RuntimeError("FULL_SHARD comparison requires at least 2 ranks")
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
        raw_model = MiniGPT(config).to(device)
        parameter_count = sum(parameter.numel() for parameter in raw_model.parameters())
        wrap_policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={Block})
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.precision)
        mixed_precision = (
            MixedPrecision(param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=dtype)
            if dtype is not None
            else None
        )
        model = FSDP(
            raw_model,
            auto_wrap_policy=wrap_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mixed_precision,
            device_id=device,
            use_orig_params=True,
            limit_all_gathers=True,
        )
        if args.activation_checkpointing:
            wrapper = partial(
                checkpoint_wrapper,
                checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                preserve_rng_state=True,
            )
            apply_activation_checkpointing(
                model,
                checkpoint_wrapper_fn=wrapper,
                check_fn=lambda module: isinstance(module, Block),
            )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        scaler = make_grad_scaler(device, args.precision)
        completed_steps = 0
        if args.resume:
            completed_steps = load_sharded_checkpoint(Path(args.resume), model, optimizer)
            if completed_steps >= args.max_steps:
                raise ValueError("checkpoint is already at or beyond --max-steps")

        torch.manual_seed(args.seed + rank)
        torch.cuda.manual_seed(args.seed + rank)
        batches = synthetic_batches(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
            device=device,
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_times: list[float] = []
        first_loss = 0.0
        final_loss = 0.0

        for step in range(completed_steps, args.max_steps):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            accumulated_loss = 0.0
            for micro_step in range(args.gradient_accumulation_steps):
                inputs, targets = next(batches)
                sync_context = (
                    model.no_sync()
                    if micro_step < args.gradient_accumulation_steps - 1
                    else nullcontext()
                )
                with sync_context:
                    with autocast_context(device, args.precision):
                        _, loss = model(inputs, targets)
                        assert loss is not None
                        scaled_loss = loss / args.gradient_accumulation_steps
                    scaler.scale(scaled_loss).backward()
                accumulated_loss += float(loss.detach()) / args.gradient_accumulation_steps
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                model.clip_grad_norm_(args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            if step == completed_steps:
                first_loss = accumulated_loss
            final_loss = accumulated_loss
            if step >= args.warmup_steps:
                step_times.append(elapsed)
            if args.log_interval > 0 and rank == 0 and (
                step == completed_steps or (step + 1) % args.log_interval == 0
            ):
                print(
                    f"rank=0 step={step + 1}/{args.max_steps} loss={accumulated_loss:.6f} "
                    f"step_ms={elapsed * 1000:.3f}",
                    flush=True,
                )

        local_avg = sum(step_times) / len(step_times)
        max_avg = reduce_value(local_avg, device, dist.ReduceOp.MAX)
        mean_first_loss = reduce_value(first_loss, device, dist.ReduceOp.SUM) / world_size
        mean_final_loss = reduce_value(final_loss, device, dist.ReduceOp.SUM) / world_size
        peak_allocated = int(
            reduce_value(float(torch.cuda.max_memory_allocated(device)), device, dist.ReduceOp.MAX)
        )
        peak_reserved = int(
            reduce_value(float(torch.cuda.max_memory_reserved(device)), device, dist.ReduceOp.MAX)
        )
        local_parameter_bytes = sum(
            parameter.numel() * parameter.element_size() for parameter in model.parameters()
        )
        max_local_parameter_bytes = int(
            reduce_value(float(local_parameter_bytes), device, dist.ReduceOp.MAX)
        )
        max_optimizer_bytes = int(
            reduce_value(float(optimizer_state_bytes(optimizer)), device, dist.ReduceOp.MAX)
        )
        checkpoint_size = 0
        if args.checkpoint:
            checkpoint_size = save_sharded_checkpoint(
                Path(args.checkpoint), model, optimizer, args.max_steps, rank
            )

        global_batch = args.batch_size * world_size * args.gradient_accumulation_steps
        metrics: dict[str, Any] = {
            "status": "ok",
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "hostname": platform.node(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device),
            "framework": "fsdp",
            "sharding_strategy": "FULL_SHARD",
            "world_size": world_size,
            "model_size": args.model_size,
            "model_config": asdict(config),
            "parameter_count": parameter_count,
            "precision": args.precision,
            "activation_checkpointing": args.activation_checkpointing,
            "local_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "global_batch_size": global_batch,
            "seq_len": args.seq_len,
            "max_steps": args.max_steps,
            "resumed_from_step": completed_steps,
            "first_loss": mean_first_loss,
            "final_loss": mean_final_loss,
            "avg_step_ms": max_avg * 1000,
            "global_tokens_per_second": global_batch * args.seq_len / max_avg,
            "peak_allocated_bytes_max_rank": peak_allocated,
            "peak_reserved_bytes_max_rank": peak_reserved,
            "local_parameter_bytes_max_rank": max_local_parameter_bytes,
            "optimizer_state_bytes_max_rank": max_optimizer_bytes,
            "checkpoint_size_bytes": checkpoint_size,
            "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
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
    parser.add_argument("--model-size", choices=tuple(MODEL_PRESETS), default="medium")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=110)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--dist-timeout-sec", type=int, default=120)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--resume", default="")
    parser.add_argument("--metrics-json", default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_steps <= 0 or args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        raise ValueError("require max_steps > 0 and 0 <= warmup_steps < max_steps")
    run(args)


if __name__ == "__main__":
    main()
