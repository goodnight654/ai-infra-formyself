from kvforge.benchmark.lmcache_offload import (
    CacheCounters,
    build_eviction_prompts,
    cache_counter_delta,
    parse_cache_counters,
    parse_gpu_kv_capacity_tokens,
    parse_lmcache_transfers,
    summarize_lmcache_transfers,
)


def test_cache_counters_and_deltas_include_external_cache() -> None:
    before = parse_cache_counters(
        """
vllm:prefix_cache_queries_total{engine="0"} 100
vllm:prefix_cache_hits_total{engine="0"} 80
vllm:external_prefix_cache_queries_total{engine="0"} 40
vllm:external_prefix_cache_hits_total{engine="0"} 30
"""
    )
    after = CacheCounters(200, 120, 90, 70)
    assert before == CacheCounters(100, 80, 40, 30)
    assert cache_counter_delta(before, after) == {
        "prefix_queries": 100,
        "prefix_hits": 40,
        "external_prefix_queries": 50,
        "external_prefix_hits": 40,
    }


def test_lmcache_transfer_and_gpu_capacity_parsing() -> None:
    text = """
GPU KV cache size: 128,192 tokens
Stored 4096 out of total 4096 tokens. size: 0.0469 GB, cost 3.3729 ms, throughput: 13.8975 GB/s; offload_time: 3 ms
Retrieved 256 out of 256 required tokens (from 4096 total tokens). size: 0.0029 gb, cost 0.1672 ms, throughput: 17.5212 GB/s;
"""
    transfers = parse_lmcache_transfers(text)
    assert parse_gpu_kv_capacity_tokens(text) == 128192
    assert [item.operation for item in transfers] == ["store", "retrieve"]
    assert transfers[0].transferred_tokens == 4096
    assert transfers[1].requested_tokens == 256
    summary = summarize_lmcache_transfers(transfers)
    assert summary["store"]["operations"] == 1
    assert summary["retrieve"]["transferred_tokens"] == 256
    assert float(summary["retrieve"]["effective_throughput_gbps"]) > 0


def test_eviction_prompts_are_disjoint_and_accounted() -> None:
    prompts = build_eviction_prompts(prompt_len=256, filler_count=3, base_token_id=10)
    assert [phase for phase, _ in prompts] == [
        "store-target",
        "filler-01",
        "filler-02",
        "filler-03",
    ]
    assert {tuple(tokens) for _, tokens in prompts} == {
        (10,) * 256,
        (11,) * 256,
        (12,) * 256,
        (13,) * 256,
    }
