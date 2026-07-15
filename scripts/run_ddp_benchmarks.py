#!/usr/bin/env python3
"""Run Stage 2 DDP benchmark matrix and aggregate CSV artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


FIELDS = [
    "status", "collected_at", "hostname", "python_version", "torch_version",
    "cuda_version", "gpu_name", "backend", "world_size", "model_size",
    "parameter_count", "precision", "local_batch_size",
    "gradient_accumulation_steps", "global_batch_size", "seq_len", "max_steps",
    "first_loss", "final_loss", "avg_step_ms", "global_tokens_per_second",
    "scaling_efficiency", "average_gpu_utilization_percent",
    "peak_allocated_bytes_max_rank", "peak_reserved_bytes_max_rank",
    "parameter_bytes_per_rank", "optimizer_state_bytes_per_rank",
    "nccl_p2p_disable", "seed",
]


def run_one(repo: Path, world_size: int, common: list[str], extra: list[str]) -> dict[str, Any]:
    command = [
        "torchrun", "--standalone", f"--nproc_per_node={world_size}",
        str(repo / "training/ddp_train.py"), *common, *extra,
    ]
    environment = os.environ.copy()
    environment.setdefault("NCCL_P2P_DISABLE", "1")
    print("$ " + " ".join(command), flush=True)
    completed = subprocess.run(
        command, cwd=repo, env=environment, text=True, capture_output=True
    )
    print(completed.stdout, end="")
    if completed.returncode != 0:
        print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"DDP benchmark failed with exit code {completed.returncode}")
    marker = next(
        (line.removeprefix("METRICS_JSON=") for line in completed.stdout.splitlines() if line.startswith("METRICS_JSON=")),
        None,
    )
    if marker is None:
        raise RuntimeError("DDP output did not contain METRICS_JSON")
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
    parser.add_argument("--model-size", choices=("tiny", "small", "medium"), default="small")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=210)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    common = [
        "--model-size", args.model_size,
        "--precision", args.precision,
        "--seq-len", str(args.seq_len),
        "--max-steps", str(args.max_steps),
        "--warmup-steps", str(args.warmup_steps),
        "--seed", str(args.seed),
        "--log-interval", "0",
    ]
    one = run_one(repo, 1, common, ["--batch-size", "8"])
    two = run_one(repo, 2, common, ["--batch-size", "8"])
    one["scaling_efficiency"] = 1.0
    two["scaling_efficiency"] = (
        float(two["global_tokens_per_second"])
        / (2 * float(one["global_tokens_per_second"]))
    )
    write_csv(repo / "benchmarks/ddp_1gpu_vs_2gpu.csv", [one, two])

    batch_rows: list[dict[str, Any]] = []
    for batch_size in (4, 8, 16, 32):
        row = two if batch_size == 8 else run_one(
            repo, 2, common, ["--batch-size", str(batch_size)]
        )
        row = dict(row)
        row["scaling_efficiency"] = ""
        batch_rows.append(row)
    write_csv(repo / "benchmarks/ddp_batch_scaling.csv", batch_rows)


if __name__ == "__main__":
    main()
