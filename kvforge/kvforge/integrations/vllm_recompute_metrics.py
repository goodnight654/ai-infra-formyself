"""vLLM stat-logger plugin exposing exact preemption recomputation counters.

vLLM 0.25 records the required values in ``PrefixCacheStats`` but its default
Prometheus logger intentionally exports only non-preempted prefix queries and
hits.  This plugin uses vLLM's public stat-logger entry point to export those
already-computed internal counts without modifying the installed runtime.
"""

from __future__ import annotations

from prometheus_client import Counter
from vllm.config import VllmConfig
from vllm.v1.metrics.loggers import AggregateStatLoggerBase
from vllm.v1.metrics.stats import IterationStats, MultiModalCacheStats, SchedulerStats

from kvforge.observability.recompute import preemption_recompute_counts


class PreemptionRecomputeStatLogger(AggregateStatLoggerBase):
    """Export rescheduled-query, surviving-hit, and recomputed-token totals."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_indexes: list[int] | None = None,
    ) -> None:
        del vllm_config
        self.engine_indexes = list(engine_indexes or [0])
        labelnames = ("engine",)
        self._preempted_requests = Counter(
            "kvforge:preempted_requests",
            "Previously preempted requests admitted again by vLLM.",
            labelnames,
        )
        self._preempted_queries = Counter(
            "kvforge:preempted_query_tokens",
            "Tokens queried when previously preempted requests are admitted again.",
            labelnames,
        )
        self._preempted_hits = Counter(
            "kvforge:preempted_hit_tokens",
            "Preempted-query tokens recovered from surviving KV cache blocks.",
            labelnames,
        )
        self._recomputed_tokens = Counter(
            "kvforge:recomputed_tokens",
            "Tokens scheduled again after preemption: preempted queries minus hits.",
            labelnames,
        )

    def record(
        self,
        scheduler_stats: SchedulerStats | None,
        iteration_stats: IterationStats | None,
        mm_cache_stats: MultiModalCacheStats | None = None,
        engine_idx: int = 0,
    ) -> None:
        del iteration_stats, mm_cache_stats
        if scheduler_stats is None:
            return
        counts = preemption_recompute_counts(scheduler_stats.prefix_cache_stats)
        labels = {"engine": str(engine_idx)}
        self._preempted_requests.labels(**labels).inc(counts["preempted_requests"])
        self._preempted_queries.labels(**labels).inc(
            counts["preempted_query_tokens"]
        )
        self._preempted_hits.labels(**labels).inc(counts["preempted_hit_tokens"])
        self._recomputed_tokens.labels(**labels).inc(counts["recomputed_tokens"])

    def log_engine_initialized(self) -> None:
        """Materialize zero-valued series before the first scheduler update."""

        for engine_idx in self.engine_indexes:
            labels = {"engine": str(engine_idx)}
            self._preempted_requests.labels(**labels)
            self._preempted_queries.labels(**labels)
            self._preempted_hits.labels(**labels)
            self._recomputed_tokens.labels(**labels)
