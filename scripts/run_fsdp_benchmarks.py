#!/usr/bin/env python3
"""Run Stage 3 DDP/FSDP memory and activation-checkpointing comparisons."""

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
    "status", "collected_at", "hostname", "torch_version", "cuda_version",
    "gpu_name", "framework", "sharding_strategy", "world_size", "model_size",
    "parameter_count", "precision", "activation_checkpointing", "local_batch_size",
    "global_batch_size", "seq_len", "max_steps", "first_loss", "final_loss",
    "avg_step_ms", "global_tokens_per_second", "peak_allocated_bytes_max_rank",
    "peak_reserved_bytes_max_rank", "local_parameter_bytes_max_rank",
    "optimizer_state_bytes_max_rank", "checkpoint_size_bytes", "nccl_p2p_disable", "seed",
]


def run_job(repo: Path, script: str, common: list[str], extra: list[str]) -> dict[str, Any]:
    command = [
        "torchrun", "--standalone", "--nproc_per_node=2",
        str(repo / script), *common, *extra,
    ]
    environment = os.environ.copy()
    environment.setdefault("NCCL_P2P_DISABLE", "1")
    print("$ " + " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=repo, env=environment, text=True, capture_output=True)
    print(completed.stdout, end="")
    if completed.returncode != 0:
        print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"benchmark failed with exit code {completed.returncode}")
    marker = next(
        (line.removeprefix("METRICS_JSON=") for line in completed.stdout.splitlines() if line.startswith("METRICS_JSON=")),
        None,
    )
    if marker is None:
        raise RuntimeError("benchmark output did not contain METRICS_JSON")
    return json.loads(marker)


def normalize_ddp(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    result.update(
        framework="ddp",
        sharding_strategy="replicated",
        activation_checkpointing=False,
        local_parameter_bytes_max_rank=row["parameter_bytes_per_rank"],
        optimizer_state_bytes_max_rank=row["optimizer_state_bytes_per_rank"],
        checkpoint_size_bytes="",
    )
    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", choices=("tiny", "small", "medium"), default="medium")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=110)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    common = [
        "--model-size", args.model_size,
        "--precision", args.precision,
        "--seq-len", str(args.seq_len),
        "--batch-size", str(args.batch_size),
        "--max-steps", str(args.max_steps),
        "--warmup-steps", str(args.warmup_steps),
        "--seed", str(args.seed),
        "--log-interval", "0",
    ]
    ddp = normalize_ddp(run_job(repo, "training/ddp_train.py", common, []))
    fsdp = run_job(repo, "training/fsdp_train.py", common, [])
    write_csv(repo / "benchmarks/ddp_vs_fsdp_memory.csv", [ddp, fsdp])

    checkpointed = run_job(
        repo, "training/fsdp_train.py", common, ["--activation-checkpointing"]
    )
    write_csv(repo / "benchmarks/fsdp_activation_checkpointing.csv", [fsdp, checkpointed])


if __name__ == "__main__":
    main()
