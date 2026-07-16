"""Native OpenAI ``n`` workload for W4 GRPO rollout benchmarking."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kvforge.benchmark.metrics import percentile
from kvforge.observability.nvml_monitor import NvmlMonitor
from kvforge.observability.prometheus import PrometheusMonitor
from kvforge.observability.system_metrics import summarize_system_metrics
from kvforge.runtime.config import RuntimeConfig


@dataclass(frozen=True)
class GenerationGroupRecord:
    request_id: str
    num_generations: int
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int
    e2e_s: float
    group_ttft_s: float | None
    choice_ttft_s: tuple[float | None, ...]
    choice_arrival_offsets_s: tuple[tuple[float, ...], ...]
    outputs: tuple[str, ...]
    status: str
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["choice_mean_itl_s"] = [
            (
                statistics.fmean(
                    current - previous
                    for previous, current in zip(arrivals, arrivals[1:])
                )
                if len(arrivals) > 1
                else None
            )
            for arrivals in self.choice_arrival_offsets_s
        ]
        return payload


async def stream_generation_group_request(
    session: Any,
    *,
    endpoint: str,
    model: str,
    prompt_tokens_payload: list[int],
    output_len: int,
    num_generations: int,
    request_id: str,
    seed: int,
    temperature: float,
    top_p: float,
) -> GenerationGroupRecord:
    """Stream one completion request containing ``n`` independent choices."""

    if num_generations <= 0:
        raise ValueError("num_generations must be positive")
    payload = {
        "model": model,
        "prompt": prompt_tokens_payload,
        "n": num_generations,
        "max_tokens": output_len,
        "min_tokens": output_len,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    started = time.perf_counter()
    arrivals: list[list[float]] = [[] for _ in range(num_generations)]
    output_chunks: list[list[str]] = [[] for _ in range(num_generations)]
    prompt_tokens = 0
    completion_tokens = 0
    cached_prompt_tokens = 0
    try:
        async with session.post(
            f"{endpoint.rstrip('/')}/v1/completions", json=payload
        ) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"HTTP {response.status}: {(await response.text())[:1000]}"
                )
            buffer = b""
            async for raw in response.content.iter_any():
                buffer += raw
                while b"\n\n" in buffer:
                    event, buffer = buffer.split(b"\n\n", 1)
                    for line in event.splitlines():
                        if not line.startswith(b"data: "):
                            continue
                        data = line[6:].strip()
                        if not data or data == b"[DONE]":
                            continue
                        body = json.loads(data)
                        usage = body.get("usage") or {}
                        prompt_tokens = max(
                            prompt_tokens, int(usage.get("prompt_tokens") or 0)
                        )
                        details = usage.get("prompt_tokens_details") or {}
                        cached_prompt_tokens = max(
                            cached_prompt_tokens,
                            int(details.get("cached_tokens") or 0),
                        )
                        completion_tokens = max(
                            completion_tokens,
                            int(usage.get("completion_tokens") or 0),
                        )
                        now = time.perf_counter() - started
                        for choice in body.get("choices") or []:
                            index = int(choice.get("index") or 0)
                            if not 0 <= index < num_generations:
                                continue
                            text = str(choice.get("text") or "")
                            if text:
                                output_chunks[index].append(text)
                                arrivals[index].append(now)
        ended = time.perf_counter()
        if any(not values for values in arrivals):
            missing = [index for index, values in enumerate(arrivals) if not values]
            raise RuntimeError(f"stream ended without tokens for choices {missing}")
        if completion_tokens <= 0:
            completion_tokens = sum(len(values) for values in arrivals)
        choice_ttft = tuple(values[0] if values else None for values in arrivals)
        return GenerationGroupRecord(
            request_id=request_id,
            num_generations=num_generations,
            prompt_tokens=prompt_tokens or len(prompt_tokens_payload),
            completion_tokens=completion_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
            e2e_s=ended - started,
            group_ttft_s=min(value for value in choice_ttft if value is not None),
            choice_ttft_s=choice_ttft,
            choice_arrival_offsets_s=tuple(tuple(values) for values in arrivals),
            outputs=tuple("".join(chunks) for chunks in output_chunks),
            status="ok",
        )
    except Exception as exc:
        return GenerationGroupRecord(
            request_id=request_id,
            num_generations=num_generations,
            prompt_tokens=0,
            completion_tokens=0,
            cached_prompt_tokens=0,
            e2e_s=time.perf_counter() - started,
            group_ttft_s=None,
            choice_ttft_s=tuple(None for _ in range(num_generations)),
            choice_arrival_offsets_s=tuple(() for _ in range(num_generations)),
            outputs=tuple("" for _ in range(num_generations)),
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )


def summarize_generation_groups(
    records: list[GenerationGroupRecord],
    *,
    wall_time_s: float,
    output_len: int,
    slo_ttft_ms: float,
    slo_itl_ms: float,
    slo_e2e_ms: float,
) -> dict[str, Any]:
    successful = [record for record in records if record.status == "ok"]
    group_ttft_ms = [
        float(record.group_ttft_s) * 1000
        for record in successful
        if record.group_ttft_s is not None
    ]
    e2e_ms = [record.e2e_s * 1000 for record in successful]
    choice_ttft_ms = [
        float(value) * 1000
        for record in successful
        for value in record.choice_ttft_s
        if value is not None
    ]
    choice_itl_ms = []
    for record in successful:
        for values in record.choice_arrival_offsets_s:
            intervals = [
                (current - previous) * 1000
                for previous, current in zip(values, values[1:])
            ]
            if intervals:
                choice_itl_ms.append(statistics.fmean(intervals))
    logical_rollouts = sum(record.num_generations for record in successful)
    logical_input = sum(
        record.prompt_tokens * record.num_generations for record in successful
    )
    total_output = sum(record.completion_tokens for record in successful)
    good = 0
    for record in successful:
        mean_itls = []
        for values in record.choice_arrival_offsets_s:
            intervals = [
                (current - previous) * 1000
                for previous, current in zip(values, values[1:])
            ]
            if intervals:
                mean_itls.append(statistics.fmean(intervals))
        if (
            record.group_ttft_s is not None
            and record.group_ttft_s * 1000 <= slo_ttft_ms
            and record.e2e_s * 1000 <= slo_e2e_ms
            and (not mean_itls or max(mean_itls) <= slo_itl_ms)
        ):
            good += 1

    def distribution(values: list[float]) -> dict[str, float]:
        return {
            "mean": statistics.fmean(values) if values else math.nan,
            "p50": percentile(values, 0.50),
            "p95": percentile(values, 0.95),
            "p99": percentile(values, 0.99),
        }

    return {
        "request_groups": len(records),
        "successful_request_groups": len(successful),
        "failed_request_groups": len(records) - len(successful),
        "logical_rollouts": logical_rollouts,
        "requested_output_len_per_rollout": output_len,
        "wall_time_s": wall_time_s,
        "group_ttft_ms": distribution(group_ttft_ms),
        "choice_ttft_ms": distribution(choice_ttft_ms),
        "choice_itl_ms": distribution(choice_itl_ms),
        "group_e2e_ms": distribution(e2e_ms),
        "request_groups_per_s": len(successful) / wall_time_s if wall_time_s else math.nan,
        "rollouts_per_s": logical_rollouts / wall_time_s if wall_time_s else math.nan,
        "input_tokens_per_s": logical_input / wall_time_s if wall_time_s else math.nan,
        "output_tokens_per_s": total_output / wall_time_s if wall_time_s else math.nan,
        "total_tokens_per_s": (
            (logical_input + total_output) / wall_time_s if wall_time_s else math.nan
        ),
        "cached_prompt_tokens": sum(
            record.cached_prompt_tokens for record in successful
        ),
        "prompt_cache_hit_rate": (
            sum(record.cached_prompt_tokens for record in successful)
            / sum(record.prompt_tokens for record in successful)
            if successful and sum(record.prompt_tokens for record in successful)
            else 0.0
        ),
        "good_request_groups": good,
        "goodput_request_groups_per_s": good / wall_time_s if wall_time_s else math.nan,
        "slo": {
            "ttft_ms": slo_ttft_ms,
            "itl_ms": slo_itl_ms,
            "e2e_ms": slo_e2e_ms,
        },
        "errors": sorted({record.error for record in records if record.error}),
    }


async def run_grpo_generation_benchmark(
    config: RuntimeConfig,
    output_dir: Path,
    *,
    prompt_tokens: list[int],
    num_generations: int,
    output_len: int = 128,
    measured_groups: int = 3,
    warmup_groups: int = 1,
) -> dict[str, Any]:
    """Run W4, reset post-warmup cache, and save request/system evidence."""

    import aiohttp
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    endpoint = f"http://{config.serve.host}:{config.serve.port}"
    timeout = aiohttp.ClientTimeout(total=config.benchmark.request_timeout_sec)
    run_id = (
        f"{config.name}-w4-n{num_generations}-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    )
    async with aiohttp.ClientSession(timeout=timeout) as session:
        warmup_records = []
        warmup_prompt = list(prompt_tokens)
        warmup_prompt[-1] = warmup_prompt[-1] + 1000
        for index in range(warmup_groups):
            warmup_records.append(
                await stream_generation_group_request(
                    session,
                    endpoint=endpoint,
                    model=config.model.served_name,
                    prompt_tokens_payload=warmup_prompt,
                    output_len=output_len,
                    num_generations=num_generations,
                    request_id=f"warmup-{index}",
                    seed=config.benchmark.seed + 10000 + index,
                    temperature=config.benchmark.temperature,
                    top_p=config.benchmark.top_p,
                )
            )
        warmup_errors = [row.error for row in warmup_records if row.status != "ok"]
        if warmup_errors:
            raise RuntimeError(f"W4 warmup failed: {warmup_errors[0]}")
        reset_path = (
            "/kvforge/cache/reset"
            if config.serve.parallel_mode == "dp"
            else "/reset_prefix_cache"
        )
        async with session.post(f"{endpoint}{reset_path}") as response:
            reset_status = response.status
            if reset_status >= 400:
                raise RuntimeError(
                    f"W4 post-warmup reset failed: HTTP {reset_status}: "
                    f"{(await response.text())[:1000]}"
                )

        prometheus = PrometheusMonitor(endpoint, config.benchmark.monitor_interval_sec)
        prometheus_before = await prometheus.snapshot(session)
        nvml = NvmlMonitor(config.benchmark.monitor_interval_sec)
        stop = asyncio.Event()
        nvml_task = asyncio.create_task(nvml.run(stop))
        prometheus_task = asyncio.create_task(prometheus.run(session, stop))
        started = time.perf_counter()
        records = []
        for index in range(measured_groups):
            records.append(
                await stream_generation_group_request(
                    session,
                    endpoint=endpoint,
                    model=config.model.served_name,
                    prompt_tokens_payload=prompt_tokens,
                    output_len=output_len,
                    num_generations=num_generations,
                    request_id=f"group-{index:03d}",
                    seed=config.benchmark.seed + index,
                    temperature=config.benchmark.temperature,
                    top_p=config.benchmark.top_p,
                )
            )
        wall_time_s = time.perf_counter() - started
        stop.set()
        await nvml_task
        await prometheus_task
        prometheus_after = await prometheus.snapshot(session)

    summary = summarize_generation_groups(
        records,
        wall_time_s=wall_time_s,
        output_len=output_len,
        slo_ttft_ms=config.benchmark.slo_ttft_ms,
        slo_itl_ms=config.benchmark.slo_itl_ms,
        slo_e2e_ms=config.benchmark.slo_e2e_ms,
    )
    summary.update(
        {
            "schema_version": 1,
            "run_id": run_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": config.to_dict(),
            "workload": {
                "name": "W4_GRPO_rollout",
                "same_prompt": True,
                "prompt_len": len(prompt_tokens),
                "output_len": output_len,
                "num_generations": num_generations,
                "measured_groups": measured_groups,
                "warmup_groups": warmup_groups,
                "post_warmup_cache_reset_status": reset_status,
                "seed": config.benchmark.seed,
                "temperature": config.benchmark.temperature,
                "top_p": config.benchmark.top_p,
            },
            "system_metrics": summarize_system_metrics(
                nvml_rows=nvml.as_dicts(),
                prometheus_rows=prometheus.as_dicts(),
                prometheus_before=prometheus_before,
                prometheus_after=prometheus_after,
                target_gpu_indices=config.serve.cuda_devices,
                wall_time_s=wall_time_s,
                original_prompt_tokens=len(prompt_tokens) * len(records),
                nccl_applicable=config.serve.parallel_mode == "tp",
            ),
            "prometheus_errors": sorted(set(prometheus.errors)),
        }
    )
    rows = [record.to_dict() for record in records]
    requests_jsonl = output_dir / f"{run_id}-requests.jsonl"
    requests_jsonl.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    requests_parquet = output_dir / f"{run_id}-requests.parquet"
    pq.write_table(pa.Table.from_pylist(rows), requests_parquet)
    nvml_jsonl = output_dir / f"{run_id}-nvml.jsonl"
    nvml_jsonl.write_text(
        "".join(json.dumps(row) + "\n" for row in nvml.as_dicts()),
        encoding="utf-8",
    )
    prometheus_jsonl = output_dir / f"{run_id}-prometheus.jsonl"
    prometheus_jsonl.write_text(
        "".join(json.dumps(row) + "\n" for row in prometheus.as_dicts()),
        encoding="utf-8",
    )
    summary_path = output_dir / f"{run_id}-summary.json"
    summary["artifacts"] = {
        "requests_jsonl": str(requests_jsonl),
        "requests_parquet": str(requests_parquet),
        "nvml_jsonl": str(nvml_jsonl),
        "prometheus_jsonl": str(prometheus_jsonl),
        "summary_json": str(summary_path),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
