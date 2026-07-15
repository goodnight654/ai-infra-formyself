#!/usr/bin/env python3
"""DistributedDataParallel Mini GPT training and measurement lab."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    from training.mini_gpt_train import (
        MODEL_PRESETS,
        MiniGPT,
        ModelConfig,
        autocast_context,
        make_grad_scaler,
        optimizer_state_bytes,
        synthetic_batches,
        unique_parameter_bytes,
    )
except ModuleNotFoundError:  # direct execution: python/torchrun training/ddp_train.py
    from mini_gpt_train import (
        MODEL_PRESETS,
        MiniGPT,
        ModelConfig,
        autocast_context,
        make_grad_scaler,
        optimizer_state_bytes,
        synthetic_batches,
        unique_parameter_bytes,
    )


def global_batch_size(local_batch_size: int, world_size: int, accumulation_steps: int) -> int:
    return local_batch_size * world_size * accumulation_steps


def scaling_efficiency(one_gpu_tokens_per_second: float, multi_gpu_tokens_per_second: float, world_size: int) -> float:
    if one_gpu_tokens_per_second <= 0 or world_size <= 0:
        return 0.0
    return multi_gpu_tokens_per_second / (one_gpu_tokens_per_second * world_size)


def distributed_max(value: float, device: torch.device) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor.item())


def distributed_mean(value: float, device: torch.device, world_size: int) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item() / world_size)


def create_ddp_profiler(profile_dir: Path, rank: int, enabled: bool):
    if not enabled:
        return None
    profile_dir.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]

    def save_trace(profiler: torch.profiler.profile) -> None:
        profiler.export_chrome_trace(str(profile_dir / f"rank{rank}_trace.json"))
        events = profiler.key_averages()
        (profile_dir / f"rank{rank}_key_averages.txt").write_text(
            events.table(sort_by="self_cuda_time_total", row_limit=40), encoding="utf-8"
        )
        device_events = [
            event
            for event in events
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        high_level_prefixes = (
            "ProfilerStep", "DistributedDataParallel", "Optimizer.", "aten::",
            "autograd::", "torch::", "c10d::", "nccl:", "record_param_comms",
        )
        kernel_events = [
            event for event in device_events if not event.key.startswith(high_level_prefixes)
        ]
        total_cuda = sum(float(event.self_device_time_total) for event in kernel_events)
        comm_cuda = sum(
            float(event.self_device_time_total)
            for event in device_events
            if "nccldevkernel_allreduce" in event.key.lower()
        )
        summary = {
            "rank": rank,
            "profiled_cuda_kernel_us": total_cuda,
            "all_reduce_kernel_cuda_us": comm_cuda,
            "all_reduce_fraction_of_profiled_cuda_kernels": comm_cuda / total_cuda if total_cuda else 0.0,
            "matched_keys": [event.key for event in device_events if "allreduce" in event.key.lower()],
        }
        (profile_dir / f"rank{rank}_comm_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=5, repeat=1),
        on_trace_ready=save_trace,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    )


def run(args: argparse.Namespace) -> dict[str, Any] | None:
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available():
        raise RuntimeError("this DDP/NCCL lab requires CUDA")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(seconds=args.dist_timeout_sec),
    )

    try:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        preset = MODEL_PRESETS[args.model_size]
        model_config = ModelConfig(
            vocab_size=args.vocab_size,
            seq_len=args.seq_len,
            dropout=args.dropout,
            **preset,
        )
        raw_model = MiniGPT(model_config).to(device)
        model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        scaler = make_grad_scaler(device, args.precision)

        # Identical model initialization above, rank-specific data below.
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

        profiler = create_ddp_profiler(Path(args.profile_dir), rank, args.profile)
        profile_context = profiler if profiler is not None else nullcontext()
        step_times: list[float] = []
        utilization_samples: list[float] = []
        first_loss = 0.0
        final_loss = 0.0
        model.train()
        optimizer.zero_grad(set_to_none=True)

        with profile_context:
            for step in range(args.max_steps):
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
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                if step == 0:
                    first_loss = accumulated_loss
                final_loss = accumulated_loss
                if step >= args.warmup_steps:
                    step_times.append(elapsed)
                    if (
                        args.util_sample_interval > 0
                        and (step - args.warmup_steps) % args.util_sample_interval == 0
                    ):
                        utilization_samples.append(float(torch.cuda.utilization(device)))

                if args.log_interval > 0 and rank == 0 and (
                    step == 0 or (step + 1) % args.log_interval == 0 or step + 1 == args.max_steps
                ):
                    print(
                        f"rank=0 step={step + 1}/{args.max_steps} local_loss={accumulated_loss:.6f} "
                        f"step_ms={elapsed * 1000:.3f}",
                        flush=True,
                    )
                if profiler is not None:
                    profiler.step()

        local_avg_step = sum(step_times) / len(step_times)
        max_avg_step = distributed_max(local_avg_step, device)
        average_final_loss = distributed_mean(final_loss, device, world_size)
        average_first_loss = distributed_mean(first_loss, device, world_size)
        max_peak_allocated = int(
            distributed_max(float(torch.cuda.max_memory_allocated(device)), device)
        )
        max_peak_reserved = int(
            distributed_max(float(torch.cuda.max_memory_reserved(device)), device)
        )
        local_util = (
            sum(utilization_samples) / len(utilization_samples) if utilization_samples else 0.0
        )
        average_util = distributed_mean(local_util, device, world_size)
        tokens_per_step = global_batch_size(
            args.batch_size, world_size, args.gradient_accumulation_steps
        ) * args.seq_len

        metrics: dict[str, Any] = {
            "status": "ok",
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "hostname": platform.node(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device),
            "backend": dist.get_backend(),
            "world_size": world_size,
            "model_size": args.model_size,
            "model_config": asdict(model_config),
            "parameter_count": sum(parameter.numel() for parameter in raw_model.parameters()),
            "precision": args.precision,
            "local_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "global_batch_size": global_batch_size(
                args.batch_size, world_size, args.gradient_accumulation_steps
            ),
            "seq_len": args.seq_len,
            "max_steps": args.max_steps,
            "first_loss": average_first_loss,
            "final_loss": average_final_loss,
            "avg_step_ms": max_avg_step * 1000,
            "global_tokens_per_second": tokens_per_step / max_avg_step,
            "average_gpu_utilization_percent": average_util,
            "peak_allocated_bytes_max_rank": max_peak_allocated,
            "peak_reserved_bytes_max_rank": max_peak_reserved,
            "parameter_bytes_per_rank": unique_parameter_bytes(raw_model),
            "optimizer_state_bytes_per_rank": optimizer_state_bytes(optimizer),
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
    parser.add_argument("--model-size", choices=tuple(MODEL_PRESETS), default="small")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8, help="per-rank micro batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=110)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--util-sample-interval", type=int, default=10)
    parser.add_argument("--dist-timeout-sec", type=int, default=60)
    parser.add_argument("--metrics-json", default="")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-dir", default="benchmarks/profiler/ddp")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_steps <= 0 or args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        raise ValueError("require max_steps > 0 and 0 <= warmup_steps < max_steps")
    run(args)


if __name__ == "__main__":
    main()
