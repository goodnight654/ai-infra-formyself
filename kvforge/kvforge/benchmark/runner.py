"""OpenAI-compatible streaming benchmark with JSONL, Parquet, and NVML output."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kvforge.benchmark.metrics import RequestRecord, summarize_requests
from kvforge.benchmark.speculative_metrics import (
    fetch_spec_decode_metrics,
    spec_decode_delta,
)
from kvforge.benchmark.workloads import BenchmarkRequest, build_prompt_tokens
from kvforge.observability.nvml_monitor import NvmlMonitor
from kvforge.observability.prometheus import PrometheusMonitor
from kvforge.observability.system_metrics import summarize_system_metrics
from kvforge.runtime.config import BenchmarkConfig, RuntimeConfig


async def stream_completion_request(
    session: Any,
    semaphore: asyncio.Semaphore,
    *,
    endpoint: str,
    model: str,
    prompt_tokens_payload: list[int],
    output_len: int,
    request_id: str,
    suite_started: float,
    seed: int = 20260716,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> RequestRecord:
    payload = {
        "model": model,
        "prompt": prompt_tokens_payload,
        "max_tokens": output_len,
        "min_tokens": output_len,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    async with semaphore:
        started = time.perf_counter()
        first_token: float | None = None
        arrivals: list[float] = []
        prompt_tokens = 0
        completion_tokens = 0
        cached_prompt_tokens = 0
        replica_id = ""
        policy_version = ""
        route_key = ""
        prefix_owner_hit = False
        output_chunks: list[str] = []
        try:
            async with session.post(f"{endpoint.rstrip('/')}/v1/completions", json=payload) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:1000]}")
                replica_id = response.headers.get("X-KVForge-Replica", "")
                policy_version = response.headers.get("X-KVForge-Policy-Version", "")
                route_key = response.headers.get("X-KVForge-Route-Key", "")
                prefix_owner_hit = response.headers.get(
                    "X-KVForge-Prefix-Owner-Hit", "false"
                ).lower() == "true"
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
                            prompt_tokens = max(prompt_tokens, int(usage.get("prompt_tokens") or 0))
                            details = usage.get("prompt_tokens_details") or {}
                            cached_prompt_tokens = max(
                                cached_prompt_tokens,
                                int(details.get("cached_tokens") or 0),
                            )
                            new_total = int(usage.get("completion_tokens") or completion_tokens)
                            delta = max(0, new_total - completion_tokens)
                            choices = obj.get("choices") or []
                            if choices and choices[0].get("text"):
                                output_chunks.append(str(choices[0]["text"]))
                            if delta == 0 and choices and choices[0].get("text"):
                                delta = 1
                            if delta:
                                first_token = now if first_token is None else first_token
                                arrivals.extend([now - started] * delta)
                                completion_tokens += delta
            ended = time.perf_counter()
            if first_token is None:
                raise RuntimeError("stream ended without a completion token")
            return RequestRecord(
                request_id=request_id,
                endpoint=endpoint,
                started_offset_s=started - suite_started,
                e2e_s=ended - started,
                ttft_s=first_token - started,
                token_arrival_offsets_s=tuple(arrivals),
                prompt_tokens=prompt_tokens or len(prompt_tokens_payload),
                completion_tokens=completion_tokens,
                status="ok",
                cached_prompt_tokens=cached_prompt_tokens,
                replica_id=replica_id,
                policy_version=policy_version,
                route_key=route_key,
                prefix_owner_hit=prefix_owner_hit,
                output_text="".join(output_chunks),
            )
        except Exception as exc:
            ended = time.perf_counter()
            return RequestRecord(
                request_id=request_id,
                endpoint=endpoint,
                started_offset_s=started - suite_started,
                e2e_s=ended - started,
                ttft_s=None,
                token_arrival_offsets_s=(),
                prompt_tokens=0,
                completion_tokens=0,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )


async def run_benchmark(
    config: RuntimeConfig,
    output_dir: Path,
    *,
    benchmark_override: BenchmarkConfig | None = None,
) -> dict[str, object]:
    import aiohttp
    import pyarrow as pa
    import pyarrow.parquet as pq

    benchmark = benchmark_override or config.benchmark
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{config.name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    endpoint = f"http://{config.serve.host}:{config.serve.port}"
    semaphore = asyncio.Semaphore(benchmark.concurrency)
    timeout = aiohttp.ClientTimeout(total=benchmark.request_timeout_sec)

    suite_started = time.perf_counter()
    async with aiohttp.ClientSession(timeout=timeout) as session:
        warmups = [
            stream_completion_request(
                session,
                semaphore,
                endpoint=endpoint,
                model=config.model.served_name,
                prompt_tokens_payload=build_prompt_tokens(
                    input_len=benchmark.input_len,
                    base_token_id=benchmark.prompt_token_id,
                    request_index=benchmark.requests + index,
                    unique=benchmark.unique_prompts,
                    pattern=benchmark.prompt_pattern,
                    shared_prefix_len=benchmark.shared_prefix_len,
                    prefix_groups=benchmark.prefix_groups,
                ),
                output_len=benchmark.output_len,
                request_id=f"warmup-{index}",
                suite_started=suite_started,
                seed=benchmark.seed + benchmark.requests + index,
                temperature=benchmark.temperature,
                top_p=benchmark.top_p,
            )
            for index in range(benchmark.warmup_requests)
        ]
        warmup_records = await asyncio.gather(*warmups)
        warmup_errors = [record.error for record in warmup_records if record.status != "ok"]
        if warmup_errors:
            raise RuntimeError(f"warmup failed: {warmup_errors[0]}")

        spec_decode_before = await fetch_spec_decode_metrics(endpoint, session)
        prometheus_monitor = PrometheusMonitor(
            endpoint, benchmark.monitor_interval_sec
        )
        prometheus_before = await prometheus_monitor.snapshot(session)

        monitor = NvmlMonitor(benchmark.monitor_interval_sec)
        stop_monitor = asyncio.Event()
        monitor_task = asyncio.create_task(monitor.run(stop_monitor))
        prometheus_task = asyncio.create_task(
            prometheus_monitor.run(session, stop_monitor)
        )
        measured_started = time.perf_counter()
        records = await asyncio.gather(
            *[
                stream_completion_request(
                    session,
                    semaphore,
                    endpoint=endpoint,
                    model=config.model.served_name,
                    prompt_tokens_payload=build_prompt_tokens(
                        input_len=benchmark.input_len,
                        base_token_id=benchmark.prompt_token_id,
                        request_index=index,
                        unique=benchmark.unique_prompts,
                        pattern=benchmark.prompt_pattern,
                        shared_prefix_len=benchmark.shared_prefix_len,
                        prefix_groups=benchmark.prefix_groups,
                    ),
                    output_len=benchmark.output_len,
                    request_id=f"request-{index:05d}",
                    suite_started=measured_started,
                    seed=benchmark.seed + index,
                    temperature=benchmark.temperature,
                    top_p=benchmark.top_p,
                )
                for index in range(benchmark.requests)
            ]
        )
        wall_time_s = time.perf_counter() - measured_started
        stop_monitor.set()
        await monitor_task
        await prometheus_task
        prometheus_after = await prometheus_monitor.snapshot(session)
        spec_decode_after = await fetch_spec_decode_metrics(endpoint, session)

    summary = summarize_requests(
        records,
        wall_time_s=wall_time_s,
        slo_ttft_ms=benchmark.slo_ttft_ms,
        slo_itl_ms=benchmark.slo_itl_ms,
        slo_e2e_ms=benchmark.slo_e2e_ms,
    )
    summary.update(
        {
            "schema_version": 1,
            "run_id": run_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": config.to_dict(),
            "benchmark": {
                key: value
                for key, value in benchmark.__dict__.items()
            },
            "endpoint": endpoint,
            "nvml_sample_count": len(monitor.samples),
            "spec_decode_metrics": spec_decode_delta(
                spec_decode_before,
                spec_decode_after,
            ),
            "system_metrics": summarize_system_metrics(
                nvml_rows=monitor.as_dicts(),
                prometheus_rows=prometheus_monitor.as_dicts(),
                prometheus_before=prometheus_before,
                prometheus_after=prometheus_after,
                target_gpu_indices=config.serve.cuda_devices,
                wall_time_s=wall_time_s,
                original_prompt_tokens=sum(
                    record.prompt_tokens for record in records if record.status == "ok"
                ),
                nccl_applicable=config.serve.parallel_mode == "tp",
            ),
            "prometheus_errors": sorted(set(prometheus_monitor.errors)),
        }
    )
    request_rows = [record.to_dict() for record in records]
    requests_jsonl = output_dir / f"{run_id}-requests.jsonl"
    requests_jsonl.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in request_rows),
        encoding="utf-8",
    )
    requests_parquet = output_dir / f"{run_id}-requests.parquet"
    pq.write_table(pa.Table.from_pylist(request_rows), requests_parquet)
    nvml_jsonl = output_dir / f"{run_id}-nvml.jsonl"
    nvml_jsonl.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in monitor.as_dicts()
        ),
        encoding="utf-8",
    )
    prometheus_jsonl = output_dir / f"{run_id}-prometheus.jsonl"
    prometheus_jsonl.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in prometheus_monitor.as_dicts()
        ),
        encoding="utf-8",
    )
    summary["artifacts"] = {
        "requests_jsonl": str(requests_jsonl),
        "requests_parquet": str(requests_parquet),
        "nvml_jsonl": str(nvml_jsonl),
        "prometheus_jsonl": str(prometheus_jsonl),
    }
    summary_path = output_dir / f"{run_id}-summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary["artifacts"]["summary_json"] = str(summary_path)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def with_benchmark_overrides(
    benchmark: BenchmarkConfig,
    *,
    input_len: int | None = None,
    output_len: int | None = None,
    concurrency: int | None = None,
    requests: int | None = None,
) -> BenchmarkConfig:
    return replace(
        benchmark,
        input_len=input_len if input_len is not None else benchmark.input_len,
        output_len=output_len if output_len is not None else benchmark.output_len,
        concurrency=concurrency if concurrency is not None else benchmark.concurrency,
        requests=requests if requests is not None else benchmark.requests,
    )


async def run_planned_benchmark(
    config: RuntimeConfig,
    output_dir: Path,
    *,
    requests: list[BenchmarkRequest],
    concurrency: int,
    warmup_requests: int = 3,
    reset_cache_after_warmup: bool = False,
    initial_sequential_requests: int = 0,
) -> dict[str, object]:
    """Run a heterogeneous request plan while preserving request-level evidence."""

    import aiohttp
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not requests or concurrency <= 0:
        raise ValueError("planned benchmark requires requests and positive concurrency")
    if not 0 <= initial_sequential_requests <= len(requests):
        raise ValueError("initial_sequential_requests must fit the request plan")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = (
        f"{config.name}-mixed-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
        f"{uuid.uuid4().hex[:8]}"
    )
    endpoint = f"http://{config.serve.host}:{config.serve.port}"
    semaphore = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=config.benchmark.request_timeout_sec)
    suite_started = time.perf_counter()

    async with aiohttp.ClientSession(timeout=timeout) as session:
        warmup_plan = requests[: min(warmup_requests, len(requests))]
        warmups = await asyncio.gather(
            *[
                stream_completion_request(
                    session,
                    semaphore,
                    endpoint=endpoint,
                    model=config.model.served_name,
                    prompt_tokens_payload=list(spec.prompt_tokens),
                    output_len=spec.output_len,
                    request_id=f"warmup-{spec.workload}-{index}",
                    suite_started=suite_started,
                    seed=config.benchmark.seed + len(requests) + index,
                    temperature=config.benchmark.temperature,
                    top_p=config.benchmark.top_p,
                )
                for index, spec in enumerate(warmup_plan)
            ]
        )
        errors = [record.error for record in warmups if record.status != "ok"]
        if errors:
            raise RuntimeError(f"planned warmup failed: {errors[0]}")

        cache_reset_status: int | None = None
        if reset_cache_after_warmup:
            reset_path = (
                "/kvforge/cache/reset"
                if config.serve.parallel_mode == "dp"
                else "/reset_prefix_cache"
            )
            async with session.post(f"{endpoint}{reset_path}") as response:
                cache_reset_status = response.status
                if response.status >= 400:
                    raise RuntimeError(
                        f"post-warmup cache reset failed: HTTP {response.status}: "
                        f"{(await response.text())[:1000]}"
                    )

        prometheus_monitor = PrometheusMonitor(
            endpoint, config.benchmark.monitor_interval_sec
        )
        prometheus_before = await prometheus_monitor.snapshot(session)

        monitor = NvmlMonitor(config.benchmark.monitor_interval_sec)
        stop_monitor = asyncio.Event()
        monitor_task = asyncio.create_task(monitor.run(stop_monitor))
        prometheus_task = asyncio.create_task(
            prometheus_monitor.run(session, stop_monitor)
        )
        measured_started = time.perf_counter()
        records: list[RequestRecord] = []
        for index, spec in enumerate(requests[:initial_sequential_requests]):
            records.append(
                await stream_completion_request(
                    session,
                    semaphore,
                    endpoint=endpoint,
                    model=config.model.served_name,
                    prompt_tokens_payload=list(spec.prompt_tokens),
                    output_len=spec.output_len,
                    request_id=f"{spec.workload}-{index:05d}",
                    suite_started=measured_started,
                    seed=config.benchmark.seed + index,
                    temperature=config.benchmark.temperature,
                    top_p=config.benchmark.top_p,
                )
            )
        remaining = requests[initial_sequential_requests:]
        records.extend(
            await asyncio.gather(
                *[
                    stream_completion_request(
                        session,
                        semaphore,
                        endpoint=endpoint,
                        model=config.model.served_name,
                        prompt_tokens_payload=list(spec.prompt_tokens),
                        output_len=spec.output_len,
                        request_id=f"{spec.workload}-{index:05d}",
                        suite_started=measured_started,
                        seed=config.benchmark.seed + index,
                        temperature=config.benchmark.temperature,
                        top_p=config.benchmark.top_p,
                    )
                    for index, spec in enumerate(
                        remaining, start=initial_sequential_requests
                    )
                ]
            )
        )
        wall_time_s = time.perf_counter() - measured_started
        stop_monitor.set()
        await monitor_task
        await prometheus_task
        prometheus_after = await prometheus_monitor.snapshot(session)

    benchmark = config.benchmark
    summary = summarize_requests(
        records,
        wall_time_s=wall_time_s,
        slo_ttft_ms=benchmark.slo_ttft_ms,
        slo_itl_ms=benchmark.slo_itl_ms,
        slo_e2e_ms=benchmark.slo_e2e_ms,
    )
    counts: dict[str, int] = {}
    for spec in requests:
        counts[spec.workload] = counts.get(spec.workload, 0) + 1
    summary.update(
        {
            "schema_version": 1,
            "run_id": run_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": config.to_dict(),
            "benchmark_kind": "heterogeneous_plan",
            "concurrency": concurrency,
            "workload_counts": counts,
            "nvml_sample_count": len(monitor.samples),
            "warmup_requests": len(warmup_plan),
            "post_warmup_cache_reset": reset_cache_after_warmup,
            "post_warmup_cache_reset_status": cache_reset_status,
            "initial_sequential_requests": initial_sequential_requests,
            "system_metrics": summarize_system_metrics(
                nvml_rows=monitor.as_dicts(),
                prometheus_rows=prometheus_monitor.as_dicts(),
                prometheus_before=prometheus_before,
                prometheus_after=prometheus_after,
                target_gpu_indices=config.serve.cuda_devices,
                wall_time_s=wall_time_s,
                original_prompt_tokens=sum(
                    record.prompt_tokens for record in records if record.status == "ok"
                ),
                nccl_applicable=config.serve.parallel_mode == "tp",
            ),
            "prometheus_errors": sorted(set(prometheus_monitor.errors)),
        }
    )
    request_rows = []
    for spec, record in zip(requests, records):
        row = record.to_dict()
        row.update(
            {
                "workload": spec.workload,
                "requested_input_len": len(spec.prompt_tokens),
                "requested_output_len": spec.output_len,
                **spec.metadata,
            }
        )
        request_rows.append(row)
    requests_jsonl = output_dir / f"{run_id}-requests.jsonl"
    requests_jsonl.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in request_rows),
        encoding="utf-8",
    )
    requests_parquet = output_dir / f"{run_id}-requests.parquet"
    pq.write_table(pa.Table.from_pylist(request_rows), requests_parquet)
    nvml_jsonl = output_dir / f"{run_id}-nvml.jsonl"
    nvml_jsonl.write_text(
        "".join(json.dumps(row) + "\n" for row in monitor.as_dicts()),
        encoding="utf-8",
    )
    prometheus_jsonl = output_dir / f"{run_id}-prometheus.jsonl"
    prometheus_jsonl.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in prometheus_monitor.as_dicts()
        ),
        encoding="utf-8",
    )
    summary["artifacts"] = {
        "requests_jsonl": str(requests_jsonl),
        "requests_parquet": str(requests_parquet),
        "nvml_jsonl": str(nvml_jsonl),
        "prometheus_jsonl": str(prometheus_jsonl),
    }
    summary_path = output_dir / f"{run_id}-summary.json"
    summary["artifacts"]["summary_json"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
