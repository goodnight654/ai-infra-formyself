import pytest

from kvforge.observability.prometheus import (
    parse_prometheus_samples,
    parse_vllm_system_metrics,
    select_vllm_kv_metrics,
    system_metric_delta,
)


def test_vllm_metric_label_variants_are_aggregated() -> None:
    text = """
# TYPE vllm:prefix_cache_queries counter
vllm:prefix_cache_queries_total{engine="0"} 100
vllm:prefix_cache_queries_total{engine="1"} 50
vllm:prefix_cache_hits_total{engine="0"} 80
vllm:prefix_cache_hits_total{engine="1"} 20
vllm:kv_cache_usage_perc{engine="0"} 0.25
"""
    selected = select_vllm_kv_metrics(parse_prometheus_samples(text))
    assert selected["prefix_queries"] == 150
    assert selected["prefix_hits"] == 100
    assert selected["prefix_hit_rate"] == 2 / 3
    assert selected["kv_usage"] == 0.25


def test_formal_system_metrics_preserve_local_compute_label_and_delta() -> None:
    before = parse_vllm_system_metrics(
        '''
vllm:prompt_tokens_total{engine="0"} 100
vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} 80
vllm:prompt_tokens_by_source_total{engine="0",source="local_cache_hit"} 20
vllm:num_preemptions_total{engine="0"} 1
kvforge:preempted_requests_total{engine="0"} 1
kvforge:preempted_query_tokens_total{engine="0"} 512
kvforge:preempted_hit_tokens_total{engine="0"} 384
kvforge:recomputed_tokens_total{engine="0"} 128
vllm:kv_block_idle_before_evict_seconds_count{engine="0"} 2
vllm:kv_block_idle_before_evict_seconds_sum{engine="0"} 0.5
vllm:kv_cache_usage_perc{engine="0"} 0.25
'''
    )
    after = parse_vllm_system_metrics(
        '''
vllm:prompt_tokens_total{engine="0"} 260
vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} 210
vllm:prompt_tokens_by_source_total{engine="0",source="local_cache_hit"} 50
vllm:num_preemptions_total{engine="0"} 3
kvforge:preempted_requests_total{engine="0"} 4
kvforge:preempted_query_tokens_total{engine="0"} 2048
kvforge:preempted_hit_tokens_total{engine="0"} 1536
kvforge:recomputed_tokens_total{engine="0"} 512
vllm:kv_block_idle_before_evict_seconds_count{engine="0"} 5
vllm:kv_block_idle_before_evict_seconds_sum{engine="0"} 1.4
vllm:kv_cache_usage_perc{engine="0"} 0.75
'''
    )
    delta = system_metric_delta(before, after)
    assert before["prompt_tokens_local_compute"] == 80
    assert delta["prompt_tokens"] == 160
    assert delta["prompt_tokens_local_compute"] == 130
    assert delta["preemptions"] == 2
    assert delta["preempted_requests"] == 3
    assert delta["preempted_query_tokens"] == 1536
    assert delta["preempted_hit_tokens"] == 1152
    assert delta["recomputed_tokens"] == 384
    assert delta["recomputed_tokens_source"] == "kvforge:recomputed_tokens_total"
    assert delta["kv_block_idle_before_evict_count"] == 3
    assert delta["kv_block_idle_before_evict_sum_seconds"] == pytest.approx(0.9)
