"""Small Prometheus text parser for the vLLM metrics used by KVForge."""

from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable


_SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+"
    r"(?P<value>[-+]?(?:[0-9]*\.?[0-9]+)(?:[eE][-+]?[0-9]+)?)"
)


def parse_prometheus_samples(text: str) -> dict[str, float]:
    """Sum label variants of each metric into a compact name -> value mapping."""

    values: dict[str, float] = defaultdict(float)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_RE.match(line)
        if match:
            values[match.group("name")] += float(match.group("value"))
    return dict(values)


def select_vllm_kv_metrics(samples: dict[str, float]) -> dict[str, float]:
    aliases: dict[str, Iterable[str]] = {
        "kv_usage": ("vllm:kv_cache_usage_perc",),
        "prefix_queries": (
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_queries",
        ),
        "prefix_hits": (
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_hits",
        ),
        "evictions": (
            "vllm:kv_block_idle_before_evict_seconds_count",
            "vllm:kv_block_lifetime_seconds_count",
        ),
        "running": ("vllm:num_requests_running",),
        "waiting": ("vllm:num_requests_waiting",),
    }
    selected: dict[str, float] = {}
    for output_name, candidates in aliases.items():
        selected[output_name] = next(
            (samples[name] for name in candidates if name in samples),
            0.0,
        )
    queries = selected["prefix_queries"]
    selected["prefix_hit_rate"] = selected["prefix_hits"] / queries if queries else 0.0
    return selected


SYSTEM_COUNTER_ALIASES: dict[str, tuple[str, ...]] = {
    "prefix_queries_tokens": (
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_queries",
        "kvforge_backend_prefix_queries",
    ),
    "prefix_hits_tokens": (
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_hits",
        "kvforge_backend_prefix_hits",
    ),
    "preemptions": ("vllm:num_preemptions_total", "vllm:num_preemptions"),
    "preempted_requests": ("kvforge:preempted_requests_total",),
    "preempted_query_tokens": ("kvforge:preempted_query_tokens_total",),
    "preempted_hit_tokens": ("kvforge:preempted_hit_tokens_total",),
    "recomputed_tokens": ("kvforge:recomputed_tokens_total",),
    "prompt_tokens": ("vllm:prompt_tokens_total", "vllm:prompt_tokens"),
    "prompt_tokens_cached": (
        "vllm:prompt_tokens_cached_total",
        "vllm:prompt_tokens_cached",
    ),
    "prompt_tokens_local_compute": (
        "kvforge:prompt_tokens_local_compute_total",
    ),
    "generation_tokens": (
        "vllm:generation_tokens_total",
        "vllm:generation_tokens",
    ),
    "estimated_read_bytes": (
        "vllm:estimated_read_bytes_per_gpu_total",
        "vllm:estimated_read_bytes_per_gpu",
    ),
    "estimated_write_bytes": (
        "vllm:estimated_write_bytes_per_gpu_total",
        "vllm:estimated_write_bytes_per_gpu",
    ),
    "kv_block_idle_before_evict_count": (
        "vllm:kv_block_idle_before_evict_seconds_count",
    ),
    "kv_block_idle_before_evict_sum_seconds": (
        "vllm:kv_block_idle_before_evict_seconds_sum",
    ),
    "kv_block_lifetime_count": ("vllm:kv_block_lifetime_seconds_count",),
}

SYSTEM_GAUGE_ALIASES: dict[str, tuple[str, ...]] = {
    "kv_cache_usage_ratio": (
        "vllm:kv_cache_usage_perc",
        "kvforge_backend_kv_usage",
    ),
    "running_requests": (
        "vllm:num_requests_running",
        "kvforge_router_queue_depth",
    ),
    "waiting_requests": ("vllm:num_requests_waiting",),
}


def _first_metric(
    samples: dict[str, float], candidates: Iterable[str]
) -> tuple[float, str | None]:
    for name in candidates:
        if name in samples:
            return float(samples[name]), name
    return 0.0, None


def select_vllm_system_metrics(samples: dict[str, float]) -> dict[str, float | str | None]:
    """Select the serving counters/gauges required by ``RL_VLLM.md``.

    The returned ``*_source`` fields make alias selection auditable.  A metric
    absent from a particular vLLM build is represented as zero with a null
    source rather than being silently invented.
    """

    selected: dict[str, float | str | None] = {}
    for output_name, candidates in {
        **SYSTEM_COUNTER_ALIASES,
        **SYSTEM_GAUGE_ALIASES,
    }.items():
        value, source = _first_metric(samples, candidates)
        selected[output_name] = value
        selected[f"{output_name}_source"] = source
    queries = float(selected["prefix_queries_tokens"])
    hits = float(selected["prefix_hits_tokens"])
    selected["prefix_cache_hit_ratio"] = hits / queries if queries else 0.0
    return selected


def parse_vllm_system_metrics(text: str) -> dict[str, float | str | None]:
    """Parse metrics while preserving the ``source=local_compute`` label.

    ``parse_prometheus_samples`` intentionally sums all label variants.  That
    is correct for most counters, but the prompt-source family contains three
    mutually exclusive labels.  This helper materializes the local-compute
    series under a synthetic name before selecting the formal metric set.
    """

    samples = parse_prometheus_samples(text)
    local_compute = 0.0
    for raw_line in text.splitlines():
        if not raw_line.startswith("vllm:prompt_tokens_by_source"):
            continue
        if 'source="local_compute"' not in raw_line:
            continue
        match = _SAMPLE_RE.match(raw_line)
        if match:
            local_compute += float(match.group("value"))
    if local_compute or any(
        'source="local_compute"' in line
        for line in text.splitlines()
        if line.startswith("vllm:prompt_tokens_by_source")
    ):
        samples["kvforge:prompt_tokens_local_compute_total"] = local_compute
    return select_vllm_system_metrics(samples)


def system_metric_delta(
    before: dict[str, float | str | None],
    after: dict[str, float | str | None],
) -> dict[str, float | str | None]:
    """Delta monotonic counters while retaining their concrete source names."""

    output: dict[str, float | str | None] = {}
    for name in SYSTEM_COUNTER_ALIASES:
        before_value = float(before.get(name) or 0.0)
        after_value = float(after.get(name) or 0.0)
        value = after_value - before_value
        if value < -1e-9:
            raise ValueError(f"Prometheus counter decreased: {name}")
        output[name] = max(0.0, value)
        output[f"{name}_source"] = after.get(f"{name}_source")
    queries = float(output["prefix_queries_tokens"])
    hits = float(output["prefix_hits_tokens"])
    output["prefix_cache_hit_ratio"] = hits / queries if queries else 0.0
    return output


@dataclass(frozen=True)
class PrometheusSample:
    monotonic_offset_s: float
    values: dict[str, float | str | None]


class PrometheusMonitor:
    """Request-aligned polling of a local Prometheus text endpoint."""

    def __init__(self, endpoint: str, interval_sec: float = 0.1) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.interval_sec = interval_sec
        self.samples: list[PrometheusSample] = []
        self.errors: list[str] = []

    async def snapshot(self, session: object) -> dict[str, float | str | None] | None:
        try:
            async with session.get(f"{self.endpoint}/metrics") as response:  # type: ignore[attr-defined]
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                return parse_vllm_system_metrics(await response.text())
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            return None

    async def run(self, session: object, stop: asyncio.Event) -> None:
        started = time.perf_counter()
        while not stop.is_set():
            values = await self.snapshot(session)
            if values is not None:
                self.samples.append(
                    PrometheusSample(time.perf_counter() - started, values)
                )
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_sec)
            except TimeoutError:
                pass

    def as_dicts(self) -> list[dict[str, object]]:
        return [asdict(sample) for sample in self.samples]
