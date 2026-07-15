#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible streaming completion endpoint.

The prompt is sent as token IDs, so input_len is exact and independent of text
tokenization. TTFT is measured at the first non-empty streamed completion.
ITL is reconstructed from streamed usage counters when the server exposes them;
otherwise it uses chunk arrival times and is labelled as an approximation.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import aiohttp


@dataclass
class RequestResult:
    latency_s: float
    ttft_s: float
    output_tokens: int
    token_times: list[float]
    error: str = ""


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


async def one_request(
    session: "aiohttp.ClientSession",
    semaphore: asyncio.Semaphore,
    url: str,
    model: str,
    input_len: int,
    output_len: int,
    prompt_token_id: int,
) -> RequestResult:
    payload = {
        "model": model,
        "prompt": [prompt_token_id] * input_len,
        "max_tokens": output_len,
        "min_tokens": output_len,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    async with semaphore:
        started = time.perf_counter()
        first_token_at: float | None = None
        token_times: list[float] = []
        completion_tokens = 0
        try:
            async with session.post(url, json=payload) as response:
                if response.status != 200:
                    body = await response.text()
                    raise RuntimeError(f"HTTP {response.status}: {body[:500]}")
                buffer = b""
                async for raw in response.content.iter_any():
                    buffer += raw
                    while b"\n\n" in buffer:
                        event, buffer = buffer.split(b"\n\n", 1)
                        for line in event.splitlines():
                            if not line.startswith(b"data: "):
                                continue
                            data = line[6:].strip()
                            if data == b"[DONE]":
                                continue
                            obj = json.loads(data)
                            now = time.perf_counter()
                            usage = obj.get("usage") or {}
                            new_total = int(usage.get("completion_tokens") or completion_tokens)
                            delta = max(0, new_total - completion_tokens)
                            choices = obj.get("choices") or []
                            has_text = bool(choices and choices[0].get("text"))
                            if delta == 0 and has_text:
                                # Portable fallback: arrival-level ITL, not exact token-level ITL.
                                delta = 1
                            if delta:
                                if first_token_at is None:
                                    first_token_at = now
                                token_times.extend([now] * delta)
                                completion_tokens += delta
            ended = time.perf_counter()
            if first_token_at is None:
                raise RuntimeError("stream ended without a completion token")
            return RequestResult(
                latency_s=ended - started,
                ttft_s=first_token_at - started,
                output_tokens=completion_tokens,
                token_times=token_times,
            )
        except Exception as exc:  # preserve failures in the benchmark artifact
            ended = time.perf_counter()
            return RequestResult(ended - started, math.nan, 0, [], str(exc))


async def sample_gpu_memory(stop: asyncio.Event, interval_s: float = 0.1) -> dict[str, float]:
    peak_total = 0.0
    peak_per_gpu = 0.0
    while not stop.is_set():
        try:
            proc = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await proc.communicate()
            values = [float(line) for line in stdout.decode().splitlines() if line.strip()]
            if values:
                peak_total = max(peak_total, sum(values))
                peak_per_gpu = max(peak_per_gpu, max(values))
        except (FileNotFoundError, ValueError):
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_s)
        except TimeoutError:
            pass
    return {"peak_gpu_memory_total_mib": peak_total, "peak_gpu_memory_per_gpu_mib": peak_per_gpu}


def mean_itl(result: RequestResult) -> float:
    if len(result.token_times) < 2:
        return math.nan
    gaps = [b - a for a, b in zip(result.token_times, result.token_times[1:])]
    return statistics.fmean(gaps)


def tpot(result: RequestResult) -> float:
    if result.output_tokens < 2:
        return math.nan
    return (result.latency_s - result.ttft_s) / (result.output_tokens - 1)


async def run(args: argparse.Namespace) -> tuple[dict[str, Any], list[RequestResult]]:
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    semaphore = asyncio.Semaphore(args.concurrency)
    if args.warmup_requests:
        async with aiohttp.ClientSession(timeout=timeout) as warmup_session:
            warmup = [
                one_request(
                    warmup_session,
                    semaphore,
                    f"{args.base_url.rstrip('/')}/v1/completions",
                    args.model,
                    args.input_len,
                    args.output_len,
                    args.prompt_token_id
                    + (args.requests + index if args.unique_prompts else 0),
                )
                for index in range(args.warmup_requests)
            ]
            warmup_results = await asyncio.gather(*warmup)
            failures = [result.error for result in warmup_results if result.error]
            if failures:
                raise RuntimeError(f"warmup failed: {failures[0]}")
    stop = asyncio.Event()
    sampler = asyncio.create_task(sample_gpu_memory(stop))
    started = time.perf_counter()
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [
            one_request(
                session,
                semaphore,
                f"{args.base_url.rstrip('/')}/v1/completions",
                args.model,
                args.input_len,
                args.output_len,
                args.prompt_token_id + (index if args.unique_prompts else 0),
            )
            for index in range(args.requests)
        ]
        results = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - started
    stop.set()
    memory = await sampler

    ok = [result for result in results if not result.error]
    latencies = [result.latency_s for result in ok]
    ttfts = [result.ttft_s for result in ok]
    itls = [value for result in ok if not math.isnan(value := mean_itl(result))]
    tpots = [value for result in ok if not math.isnan(value := tpot(result))]
    total_output = sum(result.output_tokens for result in ok)
    summary: dict[str, Any] = {
        "experiment": args.experiment,
        "backend": args.backend,
        "model": args.model,
        "quantization": args.quantization,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "concurrency": args.concurrency,
        "requests": args.requests,
        "successful_requests": len(ok),
        "failed_requests": len(results) - len(ok),
        "wall_time_s": wall_s,
        "request_per_s": len(ok) / wall_s if wall_s else math.nan,
        "output_tokens_per_s": total_output / wall_s if wall_s else math.nan,
        "mean_ttft_ms": statistics.fmean(ttfts) * 1000 if ttfts else math.nan,
        "p95_ttft_ms": percentile(ttfts, 0.95) * 1000,
        "mean_itl_ms": statistics.fmean(itls) * 1000 if itls else math.nan,
        "mean_tpot_ms": statistics.fmean(tpots) * 1000 if tpots else math.nan,
        "p50_latency_ms": percentile(latencies, 0.50) * 1000,
        "p95_latency_ms": percentile(latencies, 0.95) * 1000,
        **memory,
        "errors": " | ".join(sorted({result.error for result in results if result.error})),
    }
    return summary, results


def write_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--experiment", default="")
    parser.add_argument("--backend", default="vllm")
    parser.add_argument("--model", default="infra-qwen")
    parser.add_argument("--quantization", default="none")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--prompt-token-id", type=int, default=100)
    parser.add_argument(
        "--unique-prompts",
        action="store_true",
        help="use a different valid token ID per request to avoid prefix-cache reuse",
    )
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=0,
        help="unmeasured requests issued before GPU-memory sampling and timing",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--details-json", type=Path)
    args = parser.parse_args()
    if min(args.input_len, args.output_len, args.concurrency, args.requests) < 1:
        parser.error("lengths, concurrency, and requests must be positive")
    if args.warmup_requests < 0:
        parser.error("warmup requests must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    summary, results = asyncio.run(run(args))
    write_csv(args.output, summary)
    if args.details_json:
        args.details_json.parent.mkdir(parents=True, exist_ok=True)
        args.details_json.write_text(
            json.dumps({"summary": summary, "requests": [asdict(r) for r in results]}, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2))
    if summary["failed_requests"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
