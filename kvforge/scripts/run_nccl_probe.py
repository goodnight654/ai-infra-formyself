#!/usr/bin/env python3
"""Run one bounded NCCL probe and preserve success, error, or timeout evidence."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-output", type=Path, required=True)
    parser.add_argument("--benchmark-output", type=Path, required=True)
    parser.add_argument(
        "--p2p",
        choices=("default", "disabled"),
        default="default",
    )
    parser.add_argument("--collective", choices=("all_reduce", "all_gather", "broadcast"), default="all_reduce")
    parser.add_argument("--numel", type=int, default=1)
    parser.add_argument("--timeout-sec", type=float, default=45.0)
    args = parser.parse_args()

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        "-m",
        "kvforge.hardware.nccl_bench",
        "--output",
        str(args.benchmark_output),
        "--collectives",
        args.collective,
        "--numel",
        str(args.numel),
        "--warmup",
        "0",
        "--repeat",
        "1",
        "--timeout-sec",
        str(max(5, int(args.timeout_sec) - 5)),
    ]
    environment = os.environ.copy()
    if args.p2p == "disabled":
        environment["NCCL_P2P_DISABLE"] = "1"
    else:
        environment.pop("NCCL_P2P_DISABLE", None)
    environment.setdefault("NCCL_DEBUG", "INFO")
    environment.setdefault("TORCH_DISTRIBUTED_DEBUG", "DETAIL")

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
        start_new_session=True,
    )
    status = "unknown"
    returncode: int | None = None
    try:
        stdout, stderr = process.communicate(timeout=args.timeout_sec)
        returncode = process.returncode
        status = "ok" if returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        status = "timeout"
        os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        returncode = process.returncode

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "returncode": returncode,
        "p2p_mode": args.p2p,
        "timeout_sec": args.timeout_sec,
        "command": command,
        "environment": {
            "NCCL_P2P_DISABLE": environment.get("NCCL_P2P_DISABLE"),
            "NCCL_DEBUG": environment.get("NCCL_DEBUG"),
            "TORCH_DISTRIBUTED_DEBUG": environment.get("TORCH_DISTRIBUTED_DEBUG"),
        },
        "benchmark_output": str(args.benchmark_output),
        "benchmark_output_exists": args.benchmark_output.exists(),
        "stdout_tail": stdout[-20_000:],
        "stderr_tail": stderr[-20_000:],
    }
    args.probe_output.parent.mkdir(parents=True, exist_ok=True)
    args.probe_output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.probe_output}; status={status}; returncode={returncode}")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

