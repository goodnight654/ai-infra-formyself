#!/usr/bin/env python3
"""Compare vLLM and SGLang through the same OpenAI streaming client."""

from __future__ import annotations

import os
import argparse
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "inference" / "vllm_bench" / "run_benchmark.py"
CLIENT_PYTHON = ROOT / ".venv-vllm" / "bin" / "python"
OUTPUT = ROOT / "benchmarks" / "vllm_vs_sglang.csv"
LOG_DIR = ROOT / "benchmarks" / "inference_optimization_logs"


def wait_healthy(process: subprocess.Popen[str], port: int, timeout: float = 900) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with {process.returncode}")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError("server startup timed out")


def stop(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_server(backend: str) -> tuple[subprocess.Popen[str], object, int]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    port = 8000 if backend == "vllm" else 30000
    script = ROOT / "inference" / f"{backend}_bench" / "run_server.sh"
    log = (LOG_DIR / f"{backend}_comparison_server.log").open("w", encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "MODEL": "Qwen/Qwen2.5-0.5B-Instruct",
            "SERVED_MODEL_NAME": "infra-qwen",
            "TP": "1",
            "PORT": str(port),
            "DTYPE": "bfloat16",
            "CUDA_VISIBLE_DEVICES": "0",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    if backend == "vllm":
        env.update({"MAX_MODEL_LEN": "8192", "GPU_MEMORY_UTILIZATION": "0.8"})
    else:
        env.update({"CONTEXT_LENGTH": "8192", "MEM_FRACTION_STATIC": "0.8"})
    process = subprocess.Popen(
        [str(script)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        text=True, start_new_session=True
    )
    try:
        wait_healthy(process, port)
    except BaseException:
        stop(process)
        log.close()
        raise
    return process, log, port


def benchmark(backend: str, port: int) -> None:
    subprocess.run(
        [
            str(CLIENT_PYTHON), str(BENCH),
            "--experiment", "framework_comparison",
            "--backend", backend,
            "--base-url", f"http://127.0.0.1:{port}",
            "--model", "infra-qwen",
            "--input-len", "128",
            "--output-len", "128",
            "--concurrency", "4",
            "--requests", "16",
            "--unique-prompts",
            "--warmup-requests", "4",
            "--output", str(OUTPUT),
            "--details-json", str(LOG_DIR / f"{backend}_comparison.json"),
        ], cwd=ROOT, check=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-sglang", action="store_true", help="append SGLang after a completed vLLM row")
    args = parser.parse_args()
    if not args.only_sglang:
        OUTPUT.unlink(missing_ok=True)
    for backend in (("sglang",) if args.only_sglang else ("vllm", "sglang")):
        process, log, port = run_server(backend)
        try:
            benchmark(backend, port)
        finally:
            stop(process)
            log.close()


if __name__ == "__main__":
    main()
