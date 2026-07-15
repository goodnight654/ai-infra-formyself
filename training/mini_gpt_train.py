#!/usr/bin/env python3
"""A small, self-contained GPT training lab for single-GPU infra study.

The script intentionally uses a deterministic synthetic next-token task so that
the training-system behavior can be reproduced without downloading a dataset.
It is a systems benchmark, not a language-model quality benchmark.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    seq_len: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.0


MODEL_PRESETS: dict[str, dict[str, int]] = {
    "tiny": {"n_layer": 2, "n_head": 2, "n_embd": 64},
    "small": {"n_layer": 4, "n_head": 4, "n_embd": 256},
    "medium": {"n_layer": 8, "n_head": 8, "n_embd": 512},
}


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, channels)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class MiniGPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.seq_len, config.n_embd)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq_len = tokens.shape
        if seq_len > self.config.seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds configured {self.config.seq_len}")
        positions = torch.arange(seq_len, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def synthetic_batches(
    *, batch_size: int, seq_len: int, vocab_size: int, device: torch.device
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield an unlimited, learnable sequence task: token[t+1] = token[t] + 1."""
    positions = torch.arange(seq_len + 1, device=device).unsqueeze(0)
    while True:
        starts = torch.randint(0, vocab_size, (batch_size, 1), device=device)
        sequence = (starts + positions) % vocab_size
        yield sequence[:, :-1], sequence[:, 1:]


def tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def unique_parameter_bytes(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for parameter in model.parameters():
        storage_id = parameter.untyped_storage().data_ptr()
        if storage_id not in seen:
            seen.add(storage_id)
            total += tensor_bytes(parameter)
    return total


def optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    return sum(
        tensor_bytes(value)
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return device


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32":
        return nullcontext()
    if device.type == "cpu" and precision == "fp16":
        raise ValueError("fp16 autocast is not supported by this CPU training lab; use bf16 or fp32")
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_grad_scaler(device: torch.device, precision: str) -> torch.amp.GradScaler:
    return torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and precision == "fp16")


def save_checkpoint(
    path: Path,
    *,
    model: MiniGPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    completed_steps: int,
    model_config: ModelConfig,
    train_config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 1,
        "completed_steps": completed_steps,
        "model_config": asdict(model_config),
        "train_config": train_config,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    *,
    model: MiniGPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> int:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("model_config") != asdict(model.config):
        raise ValueError("checkpoint model_config does not match the requested model configuration")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler.load_state_dict(checkpoint.get("scaler", {}))
    random.setstate(checkpoint["python_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if device.type == "cuda" and "cuda_rng_state_all" in checkpoint:
        # map_location=device also moves serialized RNG tensors to CUDA, while
        # set_rng_state_all requires CPU ByteTensors.
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state_all"]])
    return int(checkpoint["completed_steps"])


def create_profiler(profile_dir: Path, enabled: bool):
    if not enabled:
        return None
    profile_dir.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    def save_trace(profiler: torch.profiler.profile) -> None:
        profiler.export_chrome_trace(str(profile_dir / "trace.json"))
        sort_key = "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
        (profile_dir / "key_averages.txt").write_text(
            profiler.key_averages().table(sort_by=sort_key, row_limit=30), encoding="utf-8"
        )

    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=save_trace,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    )


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    if args.max_steps <= 0 or args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("max_steps, batch_size, and gradient_accumulation_steps must be positive")
    if args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < max_steps")

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    preset = MODEL_PRESETS[args.model_size]
    model_config = ModelConfig(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        dropout=args.dropout,
        **preset,
    )
    model = MiniGPT(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = make_grad_scaler(device, args.precision)
    completed_steps = 0
    if args.resume:
        completed_steps = load_checkpoint(
            Path(args.resume), model=model, optimizer=optimizer, scaler=scaler, device=device
        )
        if completed_steps >= args.max_steps:
            raise ValueError("checkpoint is already at or beyond --max-steps")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    batch_iter = synthetic_batches(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        device=device,
    )
    profiler = create_profiler(Path(args.profile_dir), args.profile)
    step_times: list[float] = []
    losses: list[float] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_config = vars(args).copy()

    profile_context = profiler if profiler is not None else nullcontext()
    with profile_context:
        for step in range(completed_steps, args.max_steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            accumulated_loss = 0.0
            for _ in range(args.gradient_accumulation_steps):
                inputs, targets = next(batch_iter)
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
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            losses.append(accumulated_loss)
            if step >= args.warmup_steps:
                step_times.append(elapsed)

            current_step = step + 1
            if args.log_interval > 0 and (
                current_step == 1 or current_step % args.log_interval == 0 or current_step == args.max_steps
            ):
                tokens = args.batch_size * args.seq_len * args.gradient_accumulation_steps
                print(
                    f"step={current_step}/{args.max_steps} loss={accumulated_loss:.6f} "
                    f"step_ms={elapsed * 1000:.3f} tokens_per_second={tokens / elapsed:.1f}",
                    flush=True,
                )
            if args.checkpoint and args.save_every > 0 and current_step % args.save_every == 0:
                save_checkpoint(
                    Path(args.checkpoint),
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    completed_steps=current_step,
                    model_config=model_config,
                    train_config=train_config,
                )
            if profiler is not None:
                profiler.step()

    if args.checkpoint:
        save_checkpoint(
            Path(args.checkpoint),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            completed_steps=args.max_steps,
            model_config=model_config,
            train_config=train_config,
        )

    avg_step_seconds = sum(step_times) / len(step_times)
    tokens_per_step = args.batch_size * args.seq_len * args.gradient_accumulation_steps
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    parameter_memory = unique_parameter_bytes(model)
    gradient_memory = sum(
        tensor_bytes(parameter.grad) for parameter in model.parameters() if parameter.grad is not None
    )
    metrics: dict[str, Any] = {
        "status": "ok",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "precision": args.precision,
        "model_size": args.model_size,
        "model_config": asdict(model_config),
        "vocab_size": model_config.vocab_size,
        "seq_len": model_config.seq_len,
        "n_layer": model_config.n_layer,
        "n_head": model_config.n_head,
        "n_embd": model_config.n_embd,
        "parameter_count": parameter_count,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "max_steps": args.max_steps,
        "resumed_from_step": completed_steps,
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "avg_step_ms": avg_step_seconds * 1000,
        "tokens_per_second": tokens_per_step / avg_step_seconds,
        "parameter_bytes": parameter_memory,
        "gradient_bytes_if_materialized": parameter_memory,
        "gradient_bytes_after_zero_grad": gradient_memory,
        "optimizer_state_bytes": optimizer_state_bytes(optimizer),
        "peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
        "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        "profile_dir": str(Path(args.profile_dir).resolve()) if args.profile else None,
        "seed": args.seed,
    }
    if args.metrics_json:
        metrics_path = Path(args.metrics_json)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("METRICS_JSON=" + json.dumps(metrics, sort_keys=True), flush=True)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--model-size", choices=tuple(MODEL_PRESETS), default="small")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--checkpoint", default="", help="checkpoint output path")
    parser.add_argument("--resume", default="", help="checkpoint input path")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--metrics-json", default="")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-dir", default="benchmarks/profiler/single_gpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
