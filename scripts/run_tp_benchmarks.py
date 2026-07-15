#!/usr/bin/env python3
"""Run TP=1 and TP=2 tiny-model experiments and verify numerical equivalence."""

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
    "gpu_name", "tp_size", "model_size", "precision", "batch_size", "seq_len",
    "max_steps", "logical_parameter_count", "local_parameter_count_max_rank",
    "initial_loss", "initial_logits_checksum", "rank_checksum_spread", "final_loss",
    "avg_step_ms", "tokens_per_second", "speedup_vs_tp1",
    "peak_allocated_bytes_max_rank", "peak_reserved_bytes_max_rank",
    "optimizer_state_bytes_max_rank", "correctness_loss_abs_error",
    "correctness_checksum_abs_error", "nccl_p2p_disable", "seed",
]


def run_one(repo: Path, tp_size: int, args: argparse.Namespace) -> dict[str, Any]:
    command = [
        "torchrun", "--standalone", f"--nproc_per_node={tp_size}",
        str(repo / "training/toy_tensor_parallel.py"),
        "--model-size", "tiny",
        "--precision", args.precision,
        "--seq-len", str(args.seq_len),
        "--batch-size", str(args.batch_size),
        "--max-steps", str(args.max_steps),
        "--warmup-steps", str(args.warmup_steps),
        "--seed", str(args.seed),
        "--log-interval", "0",
    ]
    environment = os.environ.copy()
    environment.setdefault("NCCL_P2P_DISABLE", "1")
    print("$ " + " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=repo, env=environment, text=True, capture_output=True)
    print(completed.stdout, end="")
    if completed.returncode != 0:
        print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"TP={tp_size} failed with exit code {completed.returncode}")
    marker = next(
        (line.removeprefix("METRICS_JSON=") for line in completed.stdout.splitlines() if line.startswith("METRICS_JSON=")),
        None,
    )
    if marker is None:
        raise RuntimeError("TP output did not contain METRICS_JSON")
    return json.loads(marker)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=210)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-tolerance", type=float, default=1e-5)
    parser.add_argument("--checksum-tolerance", type=float, default=1e-3)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    tp1 = run_one(repo, 1, args)
    tp2 = run_one(repo, 2, args)
    loss_error = abs(float(tp1["initial_loss"]) - float(tp2["initial_loss"]))
    checksum_error = abs(
        float(tp1["initial_logits_checksum"]) - float(tp2["initial_logits_checksum"])
    )
    if loss_error > args.loss_tolerance or checksum_error > args.checksum_tolerance:
        raise RuntimeError(
            f"TP correctness failed: loss_error={loss_error}, checksum_error={checksum_error}"
        )
    for row in (tp1, tp2):
        row["correctness_loss_abs_error"] = loss_error
        row["correctness_checksum_abs_error"] = checksum_error
        row["speedup_vs_tp1"] = float(tp1["avg_step_ms"]) / float(row["avg_step_ms"])
    output = repo / "benchmarks/tp1_vs_tp2_tiny_model.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([tp1, tp2])
    print(f"wrote {output}")
    print(f"correctness loss_error={loss_error} checksum_error={checksum_error}")


if __name__ == "__main__":
    main()
