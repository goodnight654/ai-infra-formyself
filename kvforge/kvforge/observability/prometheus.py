"""Small Prometheus text parser for the vLLM metrics used by KVForge."""

from __future__ import annotations

import re
from collections import defaultdict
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
