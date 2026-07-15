#!/usr/bin/env python3
"""Run isolated Mini GPT jobs and aggregate the required Stage 1 CSV files."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


FIELDS = [
    "status",
    "collected_at",
    "hostname",
    "python_version",
    "gpu_name",
    "torch_version",
    "cuda_version",
    "model_size",
    "vocab_size",
    "seq_len",
    "n_layer",
    "n_head",
    "n_embd",
    "precision",
    "batch_size",
    "gradient_accumulation_steps",
    "effective_batch_size",
    "max_steps",
    "parameter_count",
    "first_loss",
    "final_loss",
    "avg_step_ms",
    "tokens_per_second",
    "parameter_bytes",
    "gradient_bytes_if_materialized",
    "optimizer_state_bytes",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "seed",
]


def run_one(repo: Path, common: list[str], extra: list[str]) -> dict[str, Any]:
    command = [sys.executable, str(repo / "training/mini_gpt_train.py"), *common, *extra]
    print("$ " + " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=repo, text=True, capture_output=True)
    print(completed.stdout, end="")
    if completed.returncode != 0:
        print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"benchmark command failed with exit code {completed.returncode}")
    marker = next(
        (line.removeprefix("METRICS_JSON=") for line in completed.stdout.splitlines() if line.startswith("METRICS_JSON=")),
        None,
    )
    if marker is None:
        raise RuntimeError("benchmark output did not contain METRICS_JSON")
    return json.loads(marker)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-size", choices=("tiny", "small", "medium"), default="small")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="use a tiny matrix for CI/manual smoke tests")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    common = [
        "--device", args.device,
        "--model-size", args.model_size,
        "--seq-len", str(args.seq_len),
        "--max-steps", str(args.max_steps),
        "--warmup-steps", str(args.warmup_steps),
        "--seed", str(args.seed),
        "--log-interval", "0",
    ]
    precisions = ["fp32", "bf16"] if args.quick else ["fp32", "fp16", "bf16"]
    batches = [4, 8] if args.quick else [4, 8, 16, 32]

    amp_rows = [
        run_one(repo, common, ["--precision", precision, "--batch-size", "8"])
        for precision in precisions
    ]
    batch_rows = [
        run_one(repo, common, ["--precision", "bf16", "--batch-size", str(batch_size)])
        for batch_size in batches
    ]
    write_csv(repo / "benchmarks/single_gpu_amp_vs_fp32.csv", amp_rows)
    write_csv(repo / "benchmarks/single_gpu_batch_sweep.csv", batch_rows)


if __name__ == "__main__":
    main()
