from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from kvforge.integrations import vllm_recompute_metrics as plugin


def test_plugin_exports_exact_scheduler_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    counters: dict[str, "FakeCounter"] = {}

    class FakeCounter:
        def __init__(self, name: str, documentation: str, labels: tuple[str, ...]):
            del documentation, labels
            self.name = name
            self.value = 0
            counters[name] = self

        def labels(self, **labels: str) -> "FakeCounter":
            assert labels == {"engine": "0"}
            return self

        def inc(self, amount: int) -> None:
            self.value += amount

    monkeypatch.setattr(plugin, "Counter", FakeCounter)
    logger = plugin.PreemptionRecomputeStatLogger(
        vllm_config=SimpleNamespace(), engine_indexes=[0]
    )
    stats = SimpleNamespace(
        prefix_cache_stats=SimpleNamespace(
            preempted_requests=2,
            preempted_queries=900,
            preempted_hits=640,
        )
    )
    logger.record(stats, None, engine_idx=0)
    assert counters["kvforge:preempted_requests"].value == 2
    assert counters["kvforge:preempted_query_tokens"].value == 900
    assert counters["kvforge:preempted_hit_tokens"].value == 640
    assert counters["kvforge:recomputed_tokens"].value == 260
