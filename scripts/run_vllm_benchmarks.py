#!/usr/bin/env python3
"""Run the controlled Stage-5 vLLM benchmark matrix.

This script owns the server lifecycle. It keeps dtype, model, memory utilization,
and output length fixed while changing exactly one of TP, concurrency, or context
length in each CSV.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "inference" / "vllm_bench" / "run_server.sh"
BENCHMARK = ROOT / "inference" / "vllm_bench" / "run_benchmark.py"
VENV_PYTHON = ROOT / ".venv-vllm" / "bin" / "python"
BENCHMARK_DIR = ROOT / "benchmarks"
LOG_DIR = BENCHMARK_DIR / "vllm_logs"


def wait_healthy(port: int, process: subprocess.Popen[str], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {process.returncode}")
        try:
            with opener.open(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM did not become healthy within {timeout_s:.0f}s; see server log")


def start_server(args: argparse.Namespace, tp: int) -> tuple[subprocess.Popen[str], object]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"server_tp{tp}.log"
    log = log_path.open("w", encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "MODEL": args.model,
            "SERVED_MODEL_NAME": args.served_model_name,
            "TP": str(tp),
            "PORT": str(args.port),
            "DTYPE": args.dtype,
            "MAX_MODEL_LEN": str(args.max_model_len),
            "GPU_MEMORY_UTILIZATION": str(args.gpu_memory_utilization),
            "CUDA_VISIBLE_DEVICES": args.cuda_visible_devices,
            "HF_HOME": str(ROOT / ".cache" / "huggingface"),
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    process = subprocess.Popen(
        [str(SERVER)],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        wait_healthy(args.port, process, args.server_timeout)
    except BaseException:
        stop_server(process)
        log.close()
        raise RuntimeError(f"server TP={tp} failed; inspect {log_path}")
    return process, log


def stop_server(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def benchmark(
    args: argparse.Namespace,
    *,
    tp: int,
    input_len: int,
    output_len: int,
    concurrency: int,
    requests: int,
    output: Path,
    label: str,
) -> None:
    command = [
        str(VENV_PYTHON),
        str(BENCHMARK),
        "--base-url",
        f"http://127.0.0.1:{args.port}",
        "--model",
        args.served_model_name,
        "--tensor-parallel-size",
        str(tp),
        "--dtype",
        args.dtype,
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--input-len",
        str(input_len),
        "--output-len",
        str(output_len),
        "--concurrency",
        str(concurrency),
        "--requests",
        str(requests),
        "--output",
        str(output),
        "--details-json",
        str(LOG_DIR / f"{label}.json"),
    ]
    print(f"\n[{label}] input={input_len} output={output_len} concurrency={concurrency} requests={requests}")
    subprocess.run(command, cwd=ROOT, check=True)


def run_matrix(args: argparse.Namespace) -> None:
    outputs = {
        "tp": BENCHMARK_DIR / "vllm_tp1_vs_tp2.csv",
        "concurrency": BENCHMARK_DIR / "vllm_concurrency_sweep.csv",
        "context": BENCHMARK_DIR / "vllm_context_length_sweep.csv",
    }
    if not args.only_tp2:
        for path in outputs.values():
            path.unlink(missing_ok=True)

    for tp in ((2,) if args.only_tp2 else (1, 2)):
        process, log = start_server(args, tp)
        try:
            # Warm-up is kept out of the recorded CSV.
            warmup = LOG_DIR / "warmup.csv"
            warmup.unlink(missing_ok=True)
            benchmark(
                args,
                tp=tp,
                input_len=32,
                output_len=16,
                concurrency=1,
                requests=1,
                output=warmup,
                label=f"warmup_tp{tp}",
            )
            benchmark(
                args,
                tp=tp,
                input_len=128,
                output_len=128,
                concurrency=4,
                requests=16,
                output=outputs["tp"],
                label=f"tp{tp}_comparison",
            )
            if tp == 1:
                for concurrency in (1, 4, 8, 16, 32):
                    benchmark(
                        args,
                        tp=tp,
                        input_len=128,
                        output_len=128,
                        concurrency=concurrency,
                        requests=max(16, concurrency * 2),
                        output=outputs["concurrency"],
                        label=f"concurrency_{concurrency}",
                    )
                for input_len in (128, 512, 2048, 4096):
                    benchmark(
                        args,
                        tp=tp,
                        input_len=input_len,
                        output_len=128,
                        concurrency=4,
                        requests=16,
                        output=outputs["context"],
                        label=f"context_{input_len}",
                    )
        finally:
            stop_server(process)
            log.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--served-model-name", default="infra-qwen")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--cuda-visible-devices", default="0,1")
    parser.add_argument("--server-timeout", type=float, default=900)
    parser.add_argument(
        "--only-tp2",
        action="store_true",
        help="resume only TP=2 and append to an existing TP comparison CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not VENV_PYTHON.exists():
        raise SystemExit(f"missing isolated vLLM environment: {VENV_PYTHON}")
    run_matrix(args)


if __name__ == "__main__":
    main()
