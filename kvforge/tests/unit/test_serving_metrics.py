from __future__ import annotations

import pytest

from kvforge.benchmark.metrics import RequestRecord, percentile, summarize_requests


def test_percentile_interpolates() -> None:
    assert percentile([1.0, 3.0], 0.5) == 2.0


def test_summary_preserves_tail_latency_and_goodput() -> None:
    records = [
        RequestRecord("a", "url", 0.0, 0.4, 0.05, (0.05, 0.06, 0.07), 10, 3, "ok"),
        RequestRecord("b", "url", 0.0, 0.8, 0.20, (0.20, 0.22, 0.24), 10, 3, "ok"),
        RequestRecord("c", "url", 0.0, 0.1, None, (), 0, 0, "error", "boom"),
    ]
    summary = summarize_requests(
        records,
        wall_time_s=1.0,
        slo_ttft_ms=100,
        slo_itl_ms=15,
        slo_e2e_ms=500,
    )
    assert summary["successful_requests"] == 2
    assert summary["failed_requests"] == 1
    assert summary["p50_ttft_ms"] == pytest.approx(125.0)
    assert summary["good_requests"] == 1
    assert summary["output_tokens_per_s"] == 6

