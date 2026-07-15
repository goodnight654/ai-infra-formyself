#!/usr/bin/env python3
"""Benchmark Triton RMSNorm against the explicit PyTorch reference."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
import triton

try:
    from kernels.rmsnorm_triton import rmsnorm_torch, rmsnorm_triton
except ModuleNotFoundError:  # supports `python kernels/benchmark_rmsnorm.py`
    from rmsnorm_triton import rmsnorm_torch, rmsnorm_triton


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def benchmark_one(rows: int, hidden: int, dtype_name: str, warmup: int, rep: int) -> list[dict[str, object]]:
    dtype = DTYPES[dtype_name]
    torch.manual_seed(0)
    x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    weight = torch.randn(hidden, device="cuda", dtype=dtype)
    expected = rmsnorm_torch(x, weight)
    actual = rmsnorm_triton(x, weight)
    torch.testing.assert_close(actual, expected, rtol=2e-2 if dtype != torch.float32 else 2e-4, atol=2e-2 if dtype != torch.float32 else 2e-4)

    results: list[dict[str, object]] = []
    timings: dict[str, float] = {}
    for implementation, function in (("torch", rmsnorm_torch), ("triton", rmsnorm_triton)):
        latency_ms = triton.testing.do_bench(lambda: function(x, weight), warmup=warmup, rep=rep)
        timings[implementation] = latency_ms
        # Approximate traffic: x read + output written + one weight read per row.
        bytes_moved = (2 * rows * hidden + rows * hidden) * x.element_size()
        results.append(
            {
                "gpu": torch.cuda.get_device_name(0),
                "rows": rows,
                "hidden_size": hidden,
                "dtype": dtype_name,
                "implementation": implementation,
                "latency_ms": latency_ms,
                "effective_gbps": bytes_moved / (latency_ms / 1000) / 1e9,
                "speedup_vs_torch": 1.0,
                "max_abs_error": (actual.float() - expected.float()).abs().max().item(),
            }
        )
    speedup = timings["torch"] / timings["triton"]
    for row in results:
        if row["implementation"] == "triton":
            row["speedup_vs_torch"] = speedup
    return results


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def capture_trace(path: Path, rows: int = 1024, hidden: int = 4096) -> None:
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(hidden, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        rmsnorm_triton(x, weight)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
        for _ in range(10):
            rmsnorm_triton(x, weight)
        torch.cuda.synchronize()
    path.parent.mkdir(parents=True, exist_ok=True)
    profile.export_chrome_trace(str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/triton_rmsnorm_vs_torch.csv"))
    parser.add_argument("--trace", type=Path, default=Path("benchmarks/profiler/rmsnorm_trace.json"))
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--rep", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    rows_to_test = (128, 1024, 4096)
    hidden_sizes = (1024, 4096, 8192)
    rows = [
        row
        for dtype in ("fp16", "bf16", "fp32")
        for n_rows in rows_to_test
        for hidden in hidden_sizes
        for row in benchmark_one(n_rows, hidden, dtype, args.warmup, args.rep)
    ]
    write_csv(args.output, rows)
    capture_trace(args.trace)
    print(f"wrote {len(rows)} rows to {args.output}")
    print(f"wrote profiler trace to {args.trace}")


if __name__ == "__main__":
    main()
