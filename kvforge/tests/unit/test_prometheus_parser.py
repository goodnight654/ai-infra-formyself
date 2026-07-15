from kvforge.observability.prometheus import parse_prometheus_samples, select_vllm_kv_metrics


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
