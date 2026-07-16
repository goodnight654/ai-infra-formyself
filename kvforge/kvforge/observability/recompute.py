"""Exact preemption-recompute accounting shared by the vLLM integration."""

from __future__ import annotations

from typing import Any


def preemption_recompute_counts(prefix_cache_stats: Any) -> dict[str, int]:
    """Return exact rescheduling counts from vLLM's prefix-cache statistics.

    After a request is preempted, vLLM resets its computed-token cursor.  When
    the request is admitted again, ``preempted_queries`` is the number of
    tokens it must consider and ``preempted_hits`` is the portion recovered
    from surviving KV blocks.  Their difference is therefore the exact token
    work scheduled again, including repeated preemptions.
    """

    requests = int(getattr(prefix_cache_stats, "preempted_requests", 0))
    queries = int(getattr(prefix_cache_stats, "preempted_queries", 0))
    hits = int(getattr(prefix_cache_stats, "preempted_hits", 0))
    if min(requests, queries, hits) < 0:
        raise ValueError("vLLM preemption counters must be non-negative")
    if hits > queries:
        raise ValueError("vLLM preempted cache hits cannot exceed queries")
    return {
        "preempted_requests": requests,
        "preempted_query_tokens": queries,
        "preempted_hit_tokens": hits,
        "recomputed_tokens": queries - hits,
    }
