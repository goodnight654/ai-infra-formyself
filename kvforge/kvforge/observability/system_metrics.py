"""Formal GPU, memory, cache, and scheduler metric aggregation."""

from __future__ import annotations

import math
import statistics
from typing import Any, Iterable

from kvforge.observability.prometheus import system_metric_delta


def _mean(values: Iterable[float]) -> float | None:
    materialized = [float(value) for value in values]
    return statistics.fmean(materialized) if materialized else None


def _max(values: Iterable[float]) -> float | None:
    materialized = [float(value) for value in values]
    return max(materialized) if materialized else None


def _prom_peak(
    rows: list[dict[str, Any]], name: str
) -> float | None:
    return _max(
        float(row.get("values", {}).get(name) or 0.0)
        for row in rows
    )


def summarize_system_metrics(
    *,
    nvml_rows: list[dict[str, Any]],
    prometheus_rows: list[dict[str, Any]],
    prometheus_before: dict[str, float | str | None] | None,
    prometheus_after: dict[str, float | str | None] | None,
    target_gpu_indices: Iterable[int],
    wall_time_s: float,
    original_prompt_tokens: int,
    nccl_applicable: bool,
) -> dict[str, Any]:
    """Summarize every system signal required by the canonical plan.

    NVML's ``gpu`` utilization is the percentage of a sample interval in which
    one or more kernels execute.  On this workstation DCGM is not installed,
    so it is also reported as the explicit SM-activity proxy.  NVML's
    ``memory`` utilization is memory-controller activity, not bytes/s; modeled
    read/write bytes from vLLM provide the complementary byte-rate estimate.
    """

    targets = {int(index) for index in target_gpu_indices}
    selected_nvml = [
        row for row in nvml_rows if int(row.get("gpu_index", -1)) in targets
    ]
    gpu_util = [float(row["gpu_utilization_percent"]) for row in selected_nvml]
    memory_activity = [
        float(row["memory_utilization_percent"]) for row in selected_nvml
    ]
    memory_used = [float(row["memory_used_bytes"]) for row in selected_nvml]
    memory_total = [float(row["memory_total_bytes"]) for row in selected_nvml]
    power = [float(row["power_watts"]) for row in selected_nvml]
    temperature = [float(row["temperature_c"]) for row in selected_nvml]

    counter_delta: dict[str, float | str | None] | None = None
    if prometheus_before is not None and prometheus_after is not None:
        counter_delta = system_metric_delta(prometheus_before, prometheus_after)

    read_bytes = float((counter_delta or {}).get("estimated_read_bytes") or 0.0)
    write_bytes = float((counter_delta or {}).get("estimated_write_bytes") or 0.0)
    prompt_tokens = float((counter_delta or {}).get("prompt_tokens") or 0.0)
    local_compute = float(
        (counter_delta or {}).get("prompt_tokens_local_compute") or 0.0
    )
    preemptions = float((counter_delta or {}).get("preemptions") or 0.0)
    # vLLM internally records the complete token query and the surviving cache
    # hit when a preempted request is admitted again.  KVForge's official vLLM
    # stat-logger plugin exports their exact difference.  The public prompt
    # counters omit that replay in vLLM 0.25.1, so their old delta is retained
    # below only as a diagnostic and is not used for the formal G18 gate.
    recomputed_tokens = float((counter_delta or {}).get("recomputed_tokens") or 0.0)
    prompt_counter_replay_delta = max(
        0.0, prompt_tokens - float(original_prompt_tokens)
    )
    local_compute_replay_delta = max(
        0.0,
        local_compute
        - max(
            0.0,
            float(original_prompt_tokens)
            - float((counter_delta or {}).get("prompt_tokens_cached") or 0.0),
        ),
    )

    idle_count = float(
        (counter_delta or {}).get("kv_block_idle_before_evict_count") or 0.0
    )
    idle_sum = float(
        (counter_delta or {}).get("kv_block_idle_before_evict_sum_seconds") or 0.0
    )
    prefix_queries = float(
        (counter_delta or {}).get("prefix_queries_tokens") or 0.0
    )
    prefix_hits = float((counter_delta or {}).get("prefix_hits_tokens") or 0.0)

    return {
        "target_gpu_indices": sorted(targets),
        "nvml_sample_count": len(selected_nvml),
        "gpu_utilization_percent": {
            "mean": _mean(gpu_util),
            "peak": _max(gpu_util),
            "source": "NVML nvmlDeviceGetUtilizationRates.gpu",
        },
        "sm_activity_percent": {
            "mean": _mean(gpu_util),
            "peak": _max(gpu_util),
            "source": "NVML gpu utilization used as SM-active interval proxy; DCGM unavailable",
        },
        "hbm_gddr_usage_bytes": {
            "mean": _mean(memory_used),
            "peak": _max(memory_used),
            "total_capacity_across_target_gpus": sum(
                max(
                    (float(row["memory_total_bytes"]) for row in selected_nvml if int(row["gpu_index"]) == index),
                    default=0.0,
                )
                for index in targets
            ),
            "mean_usage_ratio": (
                _mean(
                    used / total
                    for used, total in zip(memory_used, memory_total)
                    if total
                )
            ),
            "source": "NVML device memory info",
        },
        "memory_bandwidth": {
            "controller_activity_percent_mean": _mean(memory_activity),
            "controller_activity_percent_peak": _max(memory_activity),
            "modeled_read_bytes": read_bytes,
            "modeled_write_bytes": write_bytes,
            "modeled_total_gb_per_s": (
                (read_bytes + write_bytes) / wall_time_s / 1e9
                if wall_time_s > 0
                else math.nan
            ),
            "source": "NVML memory utilization plus vLLM estimated read/write byte counters",
        },
        "power_watts": {
            "mean": _mean(power),
            "peak": _max(power),
            "source": "NVML",
        },
        "temperature_c": {
            "mean": _mean(temperature),
            "peak": _max(temperature),
            "source": "NVML",
        },
        "nccl_bandwidth": {
            "applicable_to_this_run": nccl_applicable,
            "observed_gbps": None if nccl_applicable else 0.0,
            "reason": (
                "requires an explicit collective byte/time probe"
                if nccl_applicable
                else "single-process or independent-replica serving performs no NCCL collective"
            ),
        },
        "kv_cache_usage_ratio": {
            "peak": _prom_peak(prometheus_rows, "kv_cache_usage_ratio"),
            "source": (prometheus_after or {}).get("kv_cache_usage_ratio_source"),
        },
        "prefix_cache": {
            "query_tokens": prefix_queries,
            "hit_tokens": prefix_hits,
            "hit_ratio": prefix_hits / prefix_queries if prefix_queries else 0.0,
        },
        "preemption_count": int(preemptions),
        "preempted_requests_observed": int(
            float((counter_delta or {}).get("preempted_requests") or 0.0)
        ),
        "recomputed_tokens": int(recomputed_tokens),
        "recomputed_tokens_source": (counter_delta or {}).get(
            "recomputed_tokens_source"
        ),
        "preempted_query_tokens": int(
            float((counter_delta or {}).get("preempted_query_tokens") or 0.0)
        ),
        "preempted_hit_tokens": int(
            float((counter_delta or {}).get("preempted_hit_tokens") or 0.0)
        ),
        "public_prompt_counter_replay_delta": int(prompt_counter_replay_delta),
        "public_local_compute_replay_delta": int(local_compute_replay_delta),
        "recomputed_token_semantics": (
            "exact vLLM preempted_queries minus preempted_hits, exported by the "
            "KVForge vLLM stat-logger plugin"
        ),
        "kv_block_idle_before_eviction": {
            "sample_count": int(idle_count),
            "sum_seconds": idle_sum,
            "mean_seconds": idle_sum / idle_count if idle_count else None,
            "source": (prometheus_after or {}).get(
                "kv_block_idle_before_evict_count_source"
            ),
        },
        "prometheus_counter_delta": counter_delta,
        "prometheus_sample_count": len(prometheus_rows),
    }
