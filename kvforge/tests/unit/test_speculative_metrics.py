from __future__ import annotations

from kvforge.benchmark.speculative_metrics import (
    SpecDecodeCounters,
    parse_spec_decode_metrics,
    spec_decode_delta,
)


def test_parse_spec_decode_metrics_and_position_labels() -> None:
    text = """
# HELP vllm:spec_decode_num_drafts Number of drafts
vllm:spec_decode_num_drafts_total{engine="0"} 10
vllm:spec_decode_num_draft_tokens_total{engine="0"} 30
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 18
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 9
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 6
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="2"} 3
"""
    result = parse_spec_decode_metrics(text)
    assert result == SpecDecodeCounters(
        num_drafts=10,
        num_draft_tokens=30,
        num_accepted_tokens=18,
        accepted_per_position={0: 9, 1: 6, 2: 3},
    )


def test_spec_decode_delta_reports_acceptance_rate_and_length() -> None:
    before = SpecDecodeCounters(2, 6, 3, {0: 2, 1: 1, 2: 0})
    after = SpecDecodeCounters(12, 36, 21, {0: 11, 1: 7, 2: 3})
    result = spec_decode_delta(before, after)
    assert result is not None
    assert result["num_drafts"] == 10
    assert result["num_draft_tokens"] == 30
    assert result["num_accepted_tokens"] == 18
    assert result["acceptance_rate"] == 0.6
    assert result["acceptance_length"] == 2.8
    assert result["per_position_acceptance_rates"] == {0: 0.9, 1: 0.6, 2: 0.3}


def test_no_speculative_counters_returns_none() -> None:
    assert parse_spec_decode_metrics("vllm:num_requests_total 2\n") is None
