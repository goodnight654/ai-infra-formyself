from __future__ import annotations

from kvforge.benchmark.speculative_decoding import (
    compare_request_outputs,
    extract_speculative_engine_resolution,
    request_output_digest,
    summarize_g08_records,
)


def test_extract_speculative_engine_resolution() -> None:
    log = """
Initializing a V1 LLM engine with config: speculative_config=SpeculativeConfig(method='draft_model', model='/models/draft', num_spec_tokens=3), tokenizer='x'
(EngineCore pid=1) INFO [gpu_model_runner.py:5209] Starting to load model /models/target
"""
    result = extract_speculative_engine_resolution(log)
    assert result["config_line_found"]
    assert result["speculative_enabled"]
    assert result["method"] == "draft_model"
    assert result["draft_model"] == "/models/draft"
    assert result["spec_tokens"] == 3
    assert result["model_runner"] == "V1"


def test_compare_request_outputs_requires_exact_text_and_token_count() -> None:
    baseline = [
        {"request_id": "a", "output_text": "same", "completion_tokens": 8},
        {"request_id": "b", "output_text": "base", "completion_tokens": 8},
    ]
    candidate = [
        {"request_id": "a", "output_text": "same", "completion_tokens": 8},
        {"request_id": "b", "output_text": "changed", "completion_tokens": 7},
    ]
    result = compare_request_outputs(
        baseline,
        candidate,
        expected_completion_tokens=8,
    )
    assert result["exact_match_rate"] == 0.5
    assert result["mismatch_request_ids"] == ["b"]
    assert result["completion_token_count_failures"] == ["b"]
    assert not result["pass"]
    assert request_output_digest(baseline) != request_output_digest(candidate)


def _run(variant: str, concurrency: int, repeat: int) -> dict[str, object]:
    speculative = variant != "baseline"
    tokens = int(variant.removeprefix("spec")) if speculative else None
    return {
        "concurrency": concurrency,
        "repeat": repeat,
        "sequence_agreement": {
            "candidate_request_count": 2,
            "exact_matches": 2,
            "completion_token_count_failures": [],
            "pass": True,
        },
        "summary": {
            "request_count": 2,
            "failed_requests": 0,
            "output_tokens_per_s": 100.0 + concurrency,
            "p95_ttft_ms": 20.0,
            "p95_itl_ms": 3.0,
            "mean_e2e_ms": 100.0,
            "spec_decode_metrics": (
                {
                    "num_drafts": 10,
                    "num_draft_tokens": 10 * tokens,
                    "num_accepted_tokens": 5 * tokens,
                    "accepted_per_position": {str(i): 5 for i in range(tokens)},
                    "acceptance_rate": 0.5,
                    "acceptance_length": 1 + 0.5 * tokens,
                }
                if speculative
                else None
            ),
        },
    }


def _record(variant: str) -> dict[str, object]:
    speculative = variant != "baseline"
    return {
        "variant": variant,
        "status": "ok",
        "startup_health_s": 10.0,
        "lifecycle_nvml": {"peak_memory_bytes": 4_000_000_000},
        "engine_resolution": {
            "config_line_found": True,
            "speculative_enabled": speculative,
            "method": "draft_model" if speculative else None,
            "spec_tokens": int(variant.removeprefix("spec")) if speculative else None,
            "model_runner": "V1",
        },
        "quality_suite": {
            "task_count": 16,
            "expected_task_count": 16,
            "successful_tasks": 16,
            "accuracy": 1.0,
            "strict_format_rate": 1.0,
            "baseline_comparison": {
                "compared_tasks": 16,
                "answer_match_rate": 1.0,
            },
        },
        "runs": [
            _run(variant, concurrency, repeat)
            for concurrency in (1, 16)
            for repeat in (1, 2)
        ],
    }


def test_summarize_g08_records_enforces_complete_exact_matrix() -> None:
    result = summarize_g08_records(
        [_record(variant) for variant in ("baseline", "spec1", "spec3", "spec5")],
        expected_repeats=2,
        expected_concurrencies=(1, 16),
    )
    assert result["pass"]
    spec3 = result["variants"]["spec3"]["concurrencies"]["1"]
    assert spec3["acceptance"]["num_draft_tokens"] == 60
    assert spec3["acceptance"]["acceptance_rate"] == 0.5
    assert spec3["sequence_agreement"]["exact_match_rate"] == 1.0
