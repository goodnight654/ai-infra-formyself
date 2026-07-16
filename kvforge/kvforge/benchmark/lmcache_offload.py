"""Deterministic GPU-eviction workload and evidence parsers for G11 / E10."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any

from kvforge.benchmark.runner import stream_completion_request
from kvforge.observability.prometheus import parse_prometheus_samples
from kvforge.runtime.config import RuntimeConfig


@dataclass(frozen=True)
class CacheCounters:
    prefix_queries: int
    prefix_hits: int
    external_prefix_queries: int
    external_prefix_hits: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class LMCacheTransfer:
    operation: str
    transferred_tokens: int
    requested_tokens: int
    total_tokens: int
    size_gb: float
    cost_ms: float
    throughput_gbps: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_STORE_RE = re.compile(
    r"Stored\s+(?P<transferred>\d+)\s+out of total\s+(?P<total>\d+)\s+tokens\.\s*"
    r"size:\s*(?P<size>[0-9.]+)\s*GB,\s*cost\s+(?P<cost>[0-9.]+)\s*ms,\s*"
    r"throughput:\s*(?P<throughput>[0-9.]+)\s*GB/s",
    re.IGNORECASE,
)
_RETRIEVE_RE = re.compile(
    r"Retrieved\s+(?P<transferred>\d+)\s+out of\s+(?P<required>\d+)\s+required tokens\s*"
    r"\(from\s+(?P<total>\d+)\s+total tokens\)\.\s*size:\s*"
    r"(?P<size>[0-9.]+)\s*gb,\s*cost\s+(?P<cost>[0-9.]+)\s*ms,\s*"
    r"throughput:\s*(?P<throughput>[0-9.]+)\s*GB/s",
    re.IGNORECASE,
)
_GPU_CAPACITY_RE = re.compile(r"GPU KV cache size:\s*([0-9,]+)\s+tokens")


def _counter(samples: dict[str, float], *names: str) -> int:
    return int(next((samples[name] for name in names if name in samples), 0.0))


def parse_cache_counters(text: str) -> CacheCounters:
    """Parse native-GPU and external-cache token counters from vLLM metrics."""

    samples = parse_prometheus_samples(text)
    return CacheCounters(
        prefix_queries=_counter(
            samples,
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_queries",
        ),
        prefix_hits=_counter(
            samples,
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_hits",
        ),
        external_prefix_queries=_counter(
            samples,
            "vllm:external_prefix_cache_queries_total",
            "vllm:external_prefix_cache_queries",
        ),
        external_prefix_hits=_counter(
            samples,
            "vllm:external_prefix_cache_hits_total",
            "vllm:external_prefix_cache_hits",
        ),
    )


def cache_counter_delta(before: CacheCounters, after: CacheCounters) -> dict[str, int]:
    result = {
        field: int(getattr(after, field) - getattr(before, field))
        for field in CacheCounters.__dataclass_fields__
    }
    if any(value < 0 for value in result.values()):
        raise ValueError("cache counters decreased within one server lifecycle")
    return result


def parse_lmcache_transfers(text: str) -> list[LMCacheTransfer]:
    """Extract CPU store/retrieve volume, latency and bandwidth from engine logs."""

    transfers: list[LMCacheTransfer] = []
    for line in text.splitlines():
        store = _STORE_RE.search(line)
        if store:
            transfers.append(
                LMCacheTransfer(
                    operation="store",
                    transferred_tokens=int(store["transferred"]),
                    requested_tokens=int(store["total"]),
                    total_tokens=int(store["total"]),
                    size_gb=float(store["size"]),
                    cost_ms=float(store["cost"]),
                    throughput_gbps=float(store["throughput"]),
                )
            )
            continue
        retrieve = _RETRIEVE_RE.search(line)
        if retrieve:
            transfers.append(
                LMCacheTransfer(
                    operation="retrieve",
                    transferred_tokens=int(retrieve["transferred"]),
                    requested_tokens=int(retrieve["required"]),
                    total_tokens=int(retrieve["total"]),
                    size_gb=float(retrieve["size"]),
                    cost_ms=float(retrieve["cost"]),
                    throughput_gbps=float(retrieve["throughput"]),
                )
            )
    return transfers


def summarize_lmcache_transfers(
    transfers: list[LMCacheTransfer],
) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for operation in ("store", "retrieve"):
        rows = [item for item in transfers if item.operation == operation]
        total_size = sum(item.size_gb for item in rows)
        total_cost = sum(item.cost_ms for item in rows)
        summary[operation] = {
            "operations": len(rows),
            "transferred_tokens": sum(item.transferred_tokens for item in rows),
            "size_gb": total_size,
            "cost_ms": total_cost,
            "effective_throughput_gbps": (
                total_size / (total_cost / 1000.0) if total_cost > 0 else 0.0
            ),
            "mean_reported_throughput_gbps": (
                sum(item.throughput_gbps for item in rows) / len(rows) if rows else 0.0
            ),
        }
    return summary


def parse_gpu_kv_capacity_tokens(text: str) -> int | None:
    match = _GPU_CAPACITY_RE.search(text)
    return int(match.group(1).replace(",", "")) if match else None


def build_eviction_prompts(
    *,
    prompt_len: int,
    filler_count: int,
    base_token_id: int = 1000,
) -> list[tuple[str, list[int]]]:
    """Build one target followed by mutually disjoint exact-token prefixes."""

    if prompt_len <= 0:
        raise ValueError("prompt_len must be positive")
    if filler_count <= 0:
        raise ValueError("filler_count must be positive")
    if base_token_id < 0:
        raise ValueError("base_token_id must be non-negative")
    prompts = [("store-target", [base_token_id] * prompt_len)]
    prompts.extend(
        (f"filler-{index:02d}", [base_token_id + index] * prompt_len)
        for index in range(1, filler_count + 1)
    )
    return prompts


async def fetch_cache_counters(endpoint: str, session: Any) -> CacheCounters:
    async with session.get(f"{endpoint.rstrip('/')}/metrics") as response:
        if response.status != 200:
            raise RuntimeError(f"metrics endpoint returned HTTP {response.status}")
        return parse_cache_counters(await response.text())


async def run_eviction_workload(
    config: RuntimeConfig,
    *,
    prompt_len: int,
    filler_count: int,
    output_len: int,
    base_token_id: int = 1000,
) -> dict[str, Any]:
    """Store a prefix, exceed GPU KV capacity, then revisit the first prefix."""

    import aiohttp

    if output_len <= 0:
        raise ValueError("output_len must be positive")
    endpoint = f"http://{config.serve.host}:{config.serve.port}"
    prompts = build_eviction_prompts(
        prompt_len=prompt_len,
        filler_count=filler_count,
        base_token_id=base_token_id,
    )
    timeout = aiohttp.ClientTimeout(total=config.benchmark.request_timeout_sec)
    semaphore = asyncio.Semaphore(1)
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []

    async def request(phase: str, tokens: list[int]) -> None:
        record = await stream_completion_request(
            session,
            semaphore,
            endpoint=endpoint,
            model=config.model.served_name,
            prompt_tokens_payload=tokens,
            output_len=output_len,
            request_id=phase,
            suite_started=started,
        )
        rows.append({"phase": phase, "record": record.to_dict()})
        if record.status != "ok":
            raise RuntimeError(f"{phase} failed: {record.error}")

    async with aiohttp.ClientSession(timeout=timeout) as session:
        before = await fetch_cache_counters(endpoint, session)
        target_phase, target_tokens = prompts[0]
        await request(target_phase, target_tokens)
        after_store = await fetch_cache_counters(endpoint, session)
        for phase, tokens in prompts[1:]:
            await request(phase, tokens)
        after_fill = await fetch_cache_counters(endpoint, session)
        await request("revisit-target", target_tokens)
        after_revisit = await fetch_cache_counters(endpoint, session)

    revisit = rows[-1]["record"]
    return {
        "methodology": {
            "prompt_len": prompt_len,
            "filler_count": filler_count,
            "unique_prefixes_before_revisit": filler_count + 1,
            "working_set_tokens": prompt_len * (filler_count + 1),
            "output_len": output_len,
            "base_token_id": base_token_id,
            "request_order": [phase for phase, _ in prompts] + ["revisit-target"],
        },
        "wall_time_s": time.perf_counter() - started,
        "requests": rows,
        "metrics": {
            "before": before.to_dict(),
            "after_store": after_store.to_dict(),
            "after_fill": after_fill.to_dict(),
            "after_revisit": after_revisit.to_dict(),
            "total_delta": cache_counter_delta(before, after_revisit),
            "fill_delta": cache_counter_delta(after_store, after_fill),
            "revisit_delta": cache_counter_delta(after_fill, after_revisit),
        },
        "revisit": {
            "cached_prompt_tokens": int(revisit["cached_prompt_tokens"]),
            "prompt_tokens": int(revisit["prompt_tokens"]),
            "ttft_ms": float(revisit["ttft_s"]) * 1000.0,
            "e2e_ms": float(revisit["e2e_s"]) * 1000.0,
        },
    }


def request_rows_jsonl(workload: dict[str, Any]) -> str:
    """Serialize phase-tagged request evidence without losing tuple/list fields."""

    return "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in workload["requests"]
    )
