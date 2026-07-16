from __future__ import annotations

import pytest

from kvforge.benchmark.grpo_workload import (
    GenerationGroupRecord,
    summarize_generation_groups,
)
from kvforge.benchmark.provenance import repeated_statistics
from kvforge.observability.system_metrics import summarize_system_metrics
from kvforge.observability.recompute import preemption_recompute_counts


def test_exact_preemption_recompute_counts() -> None:
    class Stats:
        preempted_requests = 2
        preempted_queries = 900
        preempted_hits = 640

    assert preemption_recompute_counts(Stats()) == {
        "preempted_requests": 2,
        "preempted_query_tokens": 900,
        "preempted_hit_tokens": 640,
        "recomputed_tokens": 260,
    }


def test_system_summary_exposes_every_g18_signal_and_recompute() -> None:
    nvml = [
        {
            "gpu_index": 0,
            "memory_used_bytes": 10,
            "memory_total_bytes": 100,
            "gpu_utilization_percent": 60,
            "memory_utilization_percent": 40,
            "power_watts": 100.0,
            "temperature_c": 55,
        },
        {
            "gpu_index": 0,
            "memory_used_bytes": 20,
            "memory_total_bytes": 100,
            "gpu_utilization_percent": 80,
            "memory_utilization_percent": 50,
            "power_watts": 120.0,
            "temperature_c": 57,
        },
    ]
    before = {
        "prompt_tokens": 100.0,
        "prompt_tokens_source": "vllm:prompt_tokens_total",
        "prompt_tokens_local_compute": 100.0,
        "prompt_tokens_local_compute_source": "synthetic",
        "prompt_tokens_cached": 0.0,
        "prompt_tokens_cached_source": "synthetic",
        "preemptions": 0.0,
        "preemptions_source": "synthetic",
        "preempted_requests": 0.0,
        "preempted_requests_source": "synthetic",
        "preempted_query_tokens": 0.0,
        "preempted_query_tokens_source": "synthetic",
        "preempted_hit_tokens": 0.0,
        "preempted_hit_tokens_source": "synthetic",
        "recomputed_tokens": 0.0,
        "recomputed_tokens_source": "synthetic",
        "estimated_read_bytes": 0.0,
        "estimated_read_bytes_source": "synthetic",
        "estimated_write_bytes": 0.0,
        "estimated_write_bytes_source": "synthetic",
        "kv_block_idle_before_evict_count": 0.0,
        "kv_block_idle_before_evict_count_source": "synthetic",
        "kv_block_idle_before_evict_sum_seconds": 0.0,
        "kv_block_idle_before_evict_sum_seconds_source": "synthetic",
        "prefix_queries_tokens": 0.0,
        "prefix_queries_tokens_source": "synthetic",
        "prefix_hits_tokens": 0.0,
        "prefix_hits_tokens_source": "synthetic",
        "generation_tokens": 0.0,
        "generation_tokens_source": "synthetic",
        "kv_block_lifetime_count": 0.0,
        "kv_block_lifetime_count_source": "synthetic",
    }
    after = {
        **before,
        "prompt_tokens": 300.0,
        "prompt_tokens_local_compute": 280.0,
        "preemptions": 2.0,
        "preempted_requests": 2.0,
        "preempted_query_tokens": 250.0,
        "preempted_hit_tokens": 200.0,
        "recomputed_tokens": 50.0,
        "estimated_read_bytes": 2e9,
        "estimated_write_bytes": 1e9,
        "kv_block_idle_before_evict_count": 4.0,
        "kv_block_idle_before_evict_sum_seconds": 2.0,
        "prefix_queries_tokens": 200.0,
        "prefix_hits_tokens": 100.0,
    }
    result = summarize_system_metrics(
        nvml_rows=nvml,
        prometheus_rows=[{"values": {"kv_cache_usage_ratio": 0.9}}],
        prometheus_before=before,
        prometheus_after=after,
        target_gpu_indices=[0],
        wall_time_s=2.0,
        original_prompt_tokens=150,
        nccl_applicable=False,
    )
    assert result["gpu_utilization_percent"]["mean"] == 70
    assert result["sm_activity_percent"]["peak"] == 80
    assert result["memory_bandwidth"]["modeled_total_gb_per_s"] == 1.5
    assert result["preemption_count"] == 2
    assert result["recomputed_tokens"] == 50
    assert result["preempted_query_tokens"] == 250
    assert result["preempted_hit_tokens"] == 200
    assert result["kv_block_idle_before_eviction"]["mean_seconds"] == 0.5
    assert result["prefix_cache"]["hit_ratio"] == 0.5
    assert result["kv_cache_usage_ratio"]["peak"] == 0.9


def test_w4_summary_counts_native_n_rollouts() -> None:
    record = GenerationGroupRecord(
        request_id="g",
        num_generations=2,
        prompt_tokens=10,
        completion_tokens=6,
        cached_prompt_tokens=8,
        e2e_s=0.4,
        group_ttft_s=0.1,
        choice_ttft_s=(0.1, 0.12),
        choice_arrival_offsets_s=((0.1, 0.2, 0.3), (0.12, 0.22, 0.32)),
        outputs=("abc", "def"),
        status="ok",
    )
    summary = summarize_generation_groups(
        [record],
        wall_time_s=0.5,
        output_len=3,
        slo_ttft_ms=200,
        slo_itl_ms=150,
        slo_e2e_ms=500,
    )
    assert summary["logical_rollouts"] == 2
    assert summary["rollouts_per_s"] == 4
    assert summary["input_tokens_per_s"] == 40
    assert summary["output_tokens_per_s"] == 12
    assert summary["prompt_cache_hit_rate"] == 0.8
    assert summary["good_request_groups"] == 1


def test_repeated_statistics_reports_std_and_ci95() -> None:
    result = repeated_statistics([1.0, 2.0, 3.0])
    assert result["n"] == 3
    assert result["mean"] == 2
    assert result["std_population"] == pytest.approx(0.81649658)
    assert result["ci95_half_width"] == pytest.approx(0.92395286)
