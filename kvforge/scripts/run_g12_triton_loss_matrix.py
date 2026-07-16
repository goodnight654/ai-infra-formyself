#!/usr/bin/env python3
"""Run G12/E12 PyTorch versus Triton fused GRPO loss validation and benchmark."""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import Tensor

from kvforge.rl.grpo import grpo_loss
from kvforge.rl.triton_grpo import fused_grpo_loss


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _worktree_status() -> list[str]:
    return subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_record(path: Path) -> dict[str, str]:
    resolved = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    return {
        "path": str(resolved.relative_to(ROOT)),
        "sha256": _sha256(resolved),
    }


def _dtype(name: str) -> torch.dtype:
    values = {
        "float32": torch.float32,
    }
    if name not in values:
        raise ValueError(f"unsupported formal G12 dtype: {name}")
    return values[name]


def _load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("G12 config must be a mapping")
    for name in ("repeats", "warmup_iterations", "timing_iterations"):
        if int(config.get(name, 0)) <= 0:
            raise ValueError(f"{name} must be positive")
    if int(config["repeats"]) < 3:
        raise ValueError("formal G12 requires at least three timing repeats")
    cases = config.get("cases")
    if not isinstance(cases, list) or len(cases) < 6:
        raise ValueError("formal G12 requires at least six shape cases")
    names: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("every G12 case must be a mapping")
        if str(case.get("name")) in names:
            raise ValueError("G12 case names must be unique")
        names.add(str(case.get("name")))
        if min(int(case.get("batch", 0)), int(case.get("tokens", 0))) <= 0:
            raise ValueError("G12 batch/tokens must be positive")
        _dtype(str(case.get("dtype")))
        if float(case.get("beta", 0.0)) < 0:
            raise ValueError("G12 beta must be non-negative")
    return config


def _make_inputs(
    case: dict[str, Any],
    *,
    seed: int,
    device: torch.device,
) -> dict[str, Tensor | None]:
    batch = int(case["batch"])
    tokens = int(case["tokens"])
    dtype = _dtype(str(case["dtype"]))
    generator = torch.Generator(device=device).manual_seed(seed)
    old_fp32 = -(0.5 + torch.rand((batch, tokens), device=device, generator=generator) * 5)
    current_fp32 = old_fp32 + torch.randn(
        (batch, tokens), device=device, generator=generator
    ) * 0.18
    reference_fp32 = current_fp32 + torch.randn(
        (batch, tokens), device=device, generator=generator
    ) * 0.12
    advantages = torch.randn((batch,), device=device, generator=generator)
    mask = torch.zeros((batch, tokens), device=device, dtype=torch.float32)
    zero_row = bool(case.get("include_zero_mask_row", False))
    for row in range(batch):
        if zero_row and row == 0:
            continue
        start_limit = max(1, tokens // 3)
        start = (row * 17 + 3) % start_limit
        available = tokens - start
        length = 1 + ((row * 29 + tokens // 2) % available)
        mask[row, start : start + length] = 1.0
    beta = float(case.get("beta", 0.0))
    return {
        "current": current_fp32.to(dtype),
        "old": old_fp32.to(dtype),
        "advantages": advantages,
        "mask": mask,
        "reference": reference_fp32.to(dtype) if beta else None,
    }


def _function(backend: str) -> Callable[..., tuple[Tensor, dict[str, Tensor]]]:
    if backend == "pytorch":
        return grpo_loss
    if backend == "triton":
        return fused_grpo_loss
    raise ValueError(f"unsupported backend: {backend}")


def _one_call(
    backend: str,
    inputs: dict[str, Tensor | None],
    *,
    beta: float,
) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    current = inputs["current"]
    assert isinstance(current, Tensor)
    current = current.detach().clone().requires_grad_(True)
    old = inputs["old"]
    advantages = inputs["advantages"]
    mask = inputs["mask"]
    assert isinstance(old, Tensor)
    assert isinstance(advantages, Tensor)
    assert isinstance(mask, Tensor)
    loss, metrics = _function(backend)(
        current,
        old,
        advantages,
        mask,
        clip_epsilon=0.2,
        reference_log_probs=inputs["reference"],
        beta=beta,
    )
    loss.backward()
    assert current.grad is not None
    return loss.detach(), {name: value.detach() for name, value in metrics.items()}, current.grad.detach()


def _first_call(
    backend: str,
    inputs: dict[str, Tensor | None],
    *,
    beta: float,
) -> dict[str, Any]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    loss, metrics, gradient = _one_call(backend, inputs, beta=beta)
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    return {
        "wall_s": wall,
        "loss": float(loss.cpu()),
        "metrics": {name: float(value.cpu()) for name, value in metrics.items()},
        "gradient": gradient,
    }


def _numeric_comparison(
    pytorch: dict[str, Any],
    triton: dict[str, Any],
    *,
    tolerance: dict[str, Any],
) -> dict[str, Any]:
    pytorch_grad: Tensor = pytorch["gradient"]
    triton_grad: Tensor = triton["gradient"]
    gradient_delta = (triton_grad.float() - pytorch_grad.float()).abs()
    reference_l2 = float(torch.linalg.vector_norm(pytorch_grad.float()).cpu())
    delta_l2 = float(torch.linalg.vector_norm(gradient_delta).cpu())
    gradient_l2_relative = delta_l2 / max(reference_l2, 1e-12)
    gradient_max_abs = float(gradient_delta.max().cpu())
    pytorch_flat = pytorch_grad.float().flatten()
    triton_flat = triton_grad.float().flatten()
    denominator = torch.linalg.vector_norm(pytorch_flat) * torch.linalg.vector_norm(triton_flat)
    cosine = (
        float(torch.dot(pytorch_flat, triton_flat).div(denominator).cpu())
        if float(denominator.cpu()) > 0
        else 1.0
    )
    loss_abs = abs(float(triton["loss"]) - float(pytorch["loss"]))
    metric_abs = {
        name: abs(float(triton["metrics"][name]) - float(pytorch["metrics"][name]))
        for name in pytorch["metrics"]
    }
    failures: list[str] = []
    if not math.isfinite(float(triton["loss"])):
        failures.append("triton_loss_non_finite")
    if loss_abs > float(tolerance["loss_atol"]):
        failures.append("loss_atol")
    if any(value > float(tolerance["metric_atol"]) for value in metric_abs.values()):
        failures.append("metric_atol")
    if gradient_max_abs > float(tolerance["gradient_max_atol"]):
        failures.append("gradient_max_atol")
    if gradient_l2_relative > float(tolerance["gradient_l2_rtol"]):
        failures.append("gradient_l2_rtol")
    return {
        "pytorch_loss": float(pytorch["loss"]),
        "triton_loss": float(triton["loss"]),
        "loss_abs_error": loss_abs,
        "metric_abs_errors": metric_abs,
        "gradient_max_abs_error": gradient_max_abs,
        "gradient_l2_relative_error": gradient_l2_relative,
        "gradient_cosine_similarity": cosine,
        "tolerance": tolerance,
        "failures": failures,
        "pass": not failures,
    }


def _benchmark_backend(
    backend: str,
    inputs: dict[str, Tensor | None],
    *,
    beta: float,
    warmup_iterations: int,
    timing_iterations: int,
    repeats: int,
) -> dict[str, Any]:
    current_base = inputs["current"]
    old = inputs["old"]
    advantages = inputs["advantages"]
    mask = inputs["mask"]
    assert isinstance(current_base, Tensor)
    assert isinstance(old, Tensor)
    assert isinstance(advantages, Tensor)
    assert isinstance(mask, Tensor)
    current = current_base.detach().clone().requires_grad_(True)
    function = _function(backend)

    def iteration() -> None:
        current.grad = None
        loss, _ = function(
            current,
            old,
            advantages,
            mask,
            clip_epsilon=0.2,
            reference_log_probs=inputs["reference"],
            beta=beta,
        )
        loss.backward()

    for _ in range(warmup_iterations):
        iteration()
    torch.cuda.synchronize()

    timings: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(timing_iterations):
            iteration()
        end.record()
        end.synchronize()
        timings.append(float(start.elapsed_time(end)) / timing_iterations)

    current.grad = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline_allocated = torch.cuda.memory_allocated(current.device)
    baseline_reserved = torch.cuda.memory_reserved(current.device)
    torch.cuda.reset_peak_memory_stats(current.device)
    iteration()
    torch.cuda.synchronize()
    peak_allocated = torch.cuda.max_memory_allocated(current.device)
    peak_reserved = torch.cuda.max_memory_reserved(current.device)
    numel = current.numel()
    return {
        "backend": backend,
        "timing_iterations_per_repeat": timing_iterations,
        "warmup_iterations": warmup_iterations,
        "repeat_ms": timings,
        "mean_forward_backward_ms": statistics.fmean(timings),
        "stdev_forward_backward_ms": statistics.stdev(timings) if len(timings) > 1 else 0.0,
        "tokens_per_s": numel / (statistics.fmean(timings) / 1000.0),
        "baseline_allocated_bytes": baseline_allocated,
        "peak_allocated_bytes": peak_allocated,
        "peak_allocated_increment_bytes": peak_allocated - baseline_allocated,
        "baseline_reserved_bytes": baseline_reserved,
        "peak_reserved_bytes": peak_reserved,
        "peak_reserved_increment_bytes": peak_reserved - baseline_reserved,
    }


def _provenance(config_path: Path, device: torch.device) -> dict[str, Any]:
    import triton

    files = [
        ROOT / "kvforge/rl/grpo.py",
        ROOT / "kvforge/rl/triton_grpo.py",
        ROOT / "kvforge/rl/trainer.py",
        config_path,
    ]
    properties = torch.cuda.get_device_properties(device)
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "gpu": {
            "index": device.index,
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "major": properties.major,
            "minor": properties.minor,
        },
        "sources": [_source_record(path) for path in files],
        "torch_grpo_source_sha256": hashlib.sha256(
            inspect.getsource(grpo_loss).encode()
        ).hexdigest(),
        "triton_grpo_source_sha256": hashlib.sha256(
            inspect.getsource(fused_grpo_loss).encode()
        ).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/rl/g12_triton_loss.yaml")
    )
    parser.add_argument(
        "--raw-output",
        type=Path,
        default=Path("benchmarks/raw/g12/triton_loss_timings.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/g12_triton_grpo_loss_matrix.json"),
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=Path("benchmarks/processed/g12_triton_grpo_loss_matrix.json"),
    )
    args = parser.parse_args()
    if any(path.exists() for path in (args.raw_output, args.output, args.processed_output)):
        parser.error("formal G12 outputs already exist; choose fresh paths")
    dirty = _worktree_status()
    if dirty:
        parser.error(
            "formal G12 requires a clean implementation commit; dirty entries: "
            + ", ".join(dirty[:10])
        )
    if not torch.cuda.is_available():
        parser.error("formal G12 requires CUDA")

    config = _load_config(args.config)
    device = torch.device(f"cuda:{int(config['device'])}")
    torch.cuda.set_device(device)
    records: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    validation_failures: list[str] = []
    for index, case in enumerate(config["cases"]):
        print(f"G12 case={case['name']}", flush=True)
        inputs = _make_inputs(
            case,
            seed=int(config["seed"]) + index * 101,
            device=device,
        )
        beta = float(case.get("beta", 0.0))
        pytorch_first = _first_call("pytorch", inputs, beta=beta)
        triton_first = _first_call("triton", inputs, beta=beta)
        tolerance = config["tolerances"][str(case["dtype"])]
        numeric = _numeric_comparison(
            pytorch_first,
            triton_first,
            tolerance=tolerance,
        )
        if numeric["failures"]:
            validation_failures.extend(
                f"{case['name']}: {failure}" for failure in numeric["failures"]
            )
        benchmarks = {}
        for backend in ("pytorch", "triton"):
            result = _benchmark_backend(
                backend,
                inputs,
                beta=beta,
                warmup_iterations=int(config["warmup_iterations"]),
                timing_iterations=int(config["timing_iterations"]),
                repeats=int(config["repeats"]),
            )
            benchmarks[backend] = result
            for repeat_index, value in enumerate(result["repeat_ms"], 1):
                raw_rows.append(
                    {
                        "case": case["name"],
                        "dtype": case["dtype"],
                        "batch": int(case["batch"]),
                        "tokens": int(case["tokens"]),
                        "numel": int(case["batch"]) * int(case["tokens"]),
                        "beta": beta,
                        "backend": backend,
                        "repeat": repeat_index,
                        "forward_backward_ms": value,
                    }
                )
        pytorch_benchmark = benchmarks["pytorch"]
        triton_benchmark = benchmarks["triton"]
        speedup = (
            pytorch_benchmark["mean_forward_backward_ms"]
            / triton_benchmark["mean_forward_backward_ms"]
        )
        pytorch_memory = int(pytorch_benchmark["peak_allocated_increment_bytes"])
        triton_memory = int(triton_benchmark["peak_allocated_increment_bytes"])
        record = {
            "case": case,
            "seed": int(config["seed"]) + index * 101,
            "mask_tokens": int(inputs["mask"].sum().item()),
            "mask_zero_rows": int((inputs["mask"].sum(dim=1) == 0).sum().item()),
            "first_call_wall_s": {
                "pytorch": pytorch_first["wall_s"],
                "triton": triton_first["wall_s"],
            },
            "numeric": numeric,
            "benchmarks": benchmarks,
            "comparison": {
                "forward_backward_speedup": speedup,
                "latency_change_percent": (
                    triton_benchmark["mean_forward_backward_ms"]
                    / pytorch_benchmark["mean_forward_backward_ms"]
                    - 1.0
                )
                * 100.0,
                "peak_allocated_savings_bytes": pytorch_memory - triton_memory,
                "peak_allocated_savings_percent": (
                    (1.0 - triton_memory / pytorch_memory) * 100.0
                    if pytorch_memory > 0
                    else 0.0
                ),
            },
        }
        records.append(record)

    large = [
        record
        for record in records
        if int(record["case"]["batch"]) * int(record["case"]["tokens"]) >= 32_000
    ]
    deployment_failures: list[str] = []
    if not large:
        deployment_failures.append("no_large_shape_cases")
    elif statistics.median(
        float(record["comparison"]["forward_backward_speedup"]) for record in large
    ) <= 1.0:
        deployment_failures.append("large_shape_median_speedup_not_above_one")
    if large and statistics.median(
        int(record["comparison"]["peak_allocated_savings_bytes"]) for record in large
    ) <= 0:
        deployment_failures.append("large_shape_median_memory_savings_not_positive")

    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": _git_commit(),
        "experiment": "G12 / E12 PyTorch GRPO loss versus Triton fused loss",
        "config_path": str(args.config),
        "config": config,
        "runtime_provenance": _provenance(args.config, device),
        "semantic_boundaries": {
            "timing": (
                "CUDA-event forward+analytical-backward latency after explicit warmup; "
                "first-call wall time is reported separately"
            ),
            "memory": (
                "incremental torch CUDA peak allocated bytes above live input tensors; "
                "compiler cache and non-Torch allocations are outside this counter"
            ),
            "gradient": (
                "only current-policy log-probs are differentiable; old/reference policy "
                "log-probs and advantages are fixed trainer inputs"
            ),
            "scope": (
                "loss-kernel microbenchmark; it does not claim end-to-end GRPO speedup "
                "because model forward/backward, rollout and weight sync are excluded"
            ),
        },
        "records": records,
        "expected_cases": len(config["cases"]),
        "actual_cases": len(records),
        "matrix_complete": len(records) == len(config["cases"]),
        "validation_failures": validation_failures,
        "experiment_complete": len(records) == len(config["cases"]) and not validation_failures,
        "deployment_gate_failures": deployment_failures,
        "deployment_gate_pass": not deployment_failures,
    }
    result["pass"] = result["experiment_complete"]
    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    args.raw_output.write_text(
        "".join(json.dumps(row) + "\n" for row in raw_rows),
        encoding="utf-8",
    )
    result["raw_timing_artifact"] = str(args.raw_output)
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.processed_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    args.processed_output.write_text(serialized, encoding="utf-8")
    print(
        json.dumps(
            {
                "pass": result["pass"],
                "deployment_gate_pass": result["deployment_gate_pass"],
                "validation_failures": validation_failures,
                "deployment_gate_failures": deployment_failures,
                "comparisons": {
                    record["case"]["name"]: record["comparison"] for record in records
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
