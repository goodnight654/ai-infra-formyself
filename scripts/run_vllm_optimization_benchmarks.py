#!/usr/bin/env python3
"""Run Stage-6 vLLM FP8 and prefix-caching experiments."""

from __future__ import annotations

import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "inference" / "vllm_bench" / "run_server.sh"
BENCH = ROOT / "inference" / "vllm_bench" / "run_benchmark.py"
PYTHON = ROOT / ".venv-vllm" / "bin" / "python"
LOG_DIR = ROOT / "benchmarks" / "inference_optimization_logs"
QUANT_CSV = ROOT / "benchmarks" / "quantization_comparison.csv"
PREFIX_CSV = ROOT / "benchmarks" / "prefix_cache_comparison.csv"


def wait_healthy(process: subprocess.Popen[str], timeout: float = 600) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with {process.returncode}")
        try:
            with opener.open("http://127.0.0.1:8000/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError("vLLM server startup timed out")


def stop(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def start(name: str, quantization: str, prefix: bool) -> tuple[subprocess.Popen[str], object]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = (LOG_DIR / f"{name}_server.log").open("w", encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "MODEL": "Qwen/Qwen2.5-0.5B-Instruct",
            "SERVED_MODEL_NAME": "infra-qwen",
            "TP": "1",
            "PORT": "8000",
            "DTYPE": "bfloat16",
            "MAX_MODEL_LEN": "8192",
            "GPU_MEMORY_UTILIZATION": "0.8",
            "QUANTIZATION": quantization,
            "ENABLE_PREFIX_CACHING": "1" if prefix else "0",
            "CUDA_VISIBLE_DEVICES": "0",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    process = subprocess.Popen(
        [str(SERVER)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        text=True, start_new_session=True
    )
    try:
        wait_healthy(process)
    except BaseException:
        stop(process)
        log.close()
        raise
    return process, log


def bench(output: Path, *, quantization: str, input_len: int, output_len: int, requests: int, label: str) -> None:
    subprocess.run(
        [
            str(PYTHON), str(BENCH),
            "--experiment", label,
            "--backend", "vllm",
            "--base-url", "http://127.0.0.1:8000",
            "--model", "infra-qwen",
            "--quantization", quantization,
            "--input-len", str(input_len),
            "--output-len", str(output_len),
            "--concurrency", "1" if "prefix" in label else "4",
            "--requests", str(requests),
            "--output", str(output),
            "--details-json", str(LOG_DIR / f"{label}.json"),
        ],
        cwd=ROOT,
        check=True,
    )


def main() -> None:
    QUANT_CSV.unlink(missing_ok=True)
    PREFIX_CSV.unlink(missing_ok=True)
    configurations = [
        ("bf16_prefix_on", "none", True),
        ("fp8_prefix_on", "fp8", True),
        ("bf16_prefix_off", "none", False),
    ]
    for name, quantization, prefix in configurations:
        process, log = start(name, quantization, prefix)
        try:
            if name == "bf16_prefix_on":
                bench(QUANT_CSV, quantization="none", input_len=128, output_len=128, requests=16, label="bf16_quant")
                bench(PREFIX_CSV, quantization="none", input_len=4096, output_len=16, requests=16, label="prefix_on")
            elif name == "fp8_prefix_on":
                bench(QUANT_CSV, quantization="fp8", input_len=128, output_len=128, requests=16, label="fp8_quant")
            else:
                bench(PREFIX_CSV, quantization="none", input_len=4096, output_len=16, requests=16, label="prefix_off")
        finally:
            stop(process)
            log.close()


if __name__ == "__main__":
    main()
