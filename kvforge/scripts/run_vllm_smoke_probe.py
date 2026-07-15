#!/usr/bin/env python3
"""Run a bounded vLLM smoke test and preserve hang/error evidence safely."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--probe-output", type=Path, required=True)
    parser.add_argument("--smoke-output", type=Path, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--enable-custom-all-reduce", action="store_true")
    parser.add_argument("--timeout-sec", type=float, default=75.0)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    python_path = args.python.expanduser()
    if not python_path.is_absolute():
        python_path = (Path.cwd() / python_path).absolute()
    args.smoke_output.unlink(missing_ok=True)
    command = [
        # Preserve the virtualenv entrypoint symlink. Resolving it would invoke
        # the base interpreter and lose vLLM's site-packages.
        str(python_path),
        str(root / "scripts" / "vllm_model_smoke.py"),
        "--model-path",
        str(args.model_path.resolve()),
        "--output",
        str(args.smoke_output.resolve()),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--max-model-len",
        "512",
        "--gpu-memory-utilization",
        "0.25",
        "--max-tokens",
        "16",
    ]
    if args.enable_custom_all_reduce:
        command.append("--enable-custom-all-reduce")

    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment["CUDA_VISIBLE_DEVICES"] = "0,1"
    environment["NCCL_P2P_DISABLE"] = "1"
    environment["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    process = subprocess.Popen(
        command,
        cwd=root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    status = "unknown"
    try:
        stdout, stderr = process.communicate(timeout=args.timeout_sec)
        status = "ok" if process.returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        status = "timeout"
        os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "returncode": process.returncode,
        "timeout_sec": args.timeout_sec,
        "tensor_parallel_size": args.tensor_parallel_size,
        "custom_all_reduce_enabled": args.enable_custom_all_reduce,
        "environment": {
            "CUDA_VISIBLE_DEVICES": environment["CUDA_VISIBLE_DEVICES"],
            "NCCL_P2P_DISABLE": environment["NCCL_P2P_DISABLE"],
            "VLLM_USE_FLASHINFER_SAMPLER": environment["VLLM_USE_FLASHINFER_SAMPLER"],
            "LD_LIBRARY_PATH": None,
        },
        "command": command,
        "smoke_output": str(args.smoke_output),
        "smoke_output_exists": args.smoke_output.exists(),
        "stdout_tail": stdout[-20_000:],
        "stderr_tail": stderr[-20_000:],
    }
    args.probe_output.parent.mkdir(parents=True, exist_ok=True)
    args.probe_output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {args.probe_output}; status={status}; "
        f"smoke_output={args.smoke_output.exists()}"
    )
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
