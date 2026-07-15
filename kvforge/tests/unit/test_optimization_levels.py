from __future__ import annotations

from kvforge.benchmark.optimization_levels import (
    extract_vllm_engine_resolution,
    summarize_g07_records,
)


def test_extract_vllm_engine_resolution_reads_effective_config() -> None:
    log = """
Initializing a V1 LLM engine with config: enforce_eager=False, compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, 'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: 3>, 'max_cudagraph_capture_size': 32}
Graph capturing finished in 2 secs
saved AOT compiled function to /tmp/cache/model
"""
    result = extract_vllm_engine_resolution(log)
    assert result["config_line_found"]
    assert result["enforce_eager"] is False
    assert result["compilation_mode"] == "VLLM_COMPILE"
    assert result["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert result["max_cudagraph_capture_size"] == 32
    assert result["compile_cache_status"] == "built"
    assert len(result["events"]) == 2


def _record(
    variant: str,
    *,
    eager: bool,
    graph: str,
    round_index: int = 1,
) -> dict[str, object]:
    return {
        "variant": variant,
        "round": round_index,
        "status": "ok",
        "startup_health_s": 10.0,
        "first_request": {
            "p50_e2e_ms": 100.0,
            "p50_ttft_ms": 20.0,
            "failed_requests": 0,
        },
        "steady": {
            "output_tokens_per_s": 500.0,
            "p95_ttft_ms": 30.0,
            "p95_itl_ms": 4.0,
            "failed_requests": 0,
        },
        "lifecycle_nvml": {"peak_memory_bytes": 2_000_000_000},
        "engine_resolution": {
            "config_line_found": True,
            "enforce_eager": eager,
            "compilation_mode": "NONE" if graph == "NONE" else "VLLM_COMPILE",
            "cudagraph_mode": graph,
            "compile_cache_status": (
                "built" if graph == "FULL_AND_PIECEWISE" else "not_used"
            ),
        },
    }


def test_summarize_g07_records_requires_expected_effective_modes() -> None:
    records = [
        _record("eager", eager=True, graph="NONE"),
        _record("default_graph", eager=False, graph="FULL_AND_PIECEWISE"),
        _record("o0", eager=False, graph="NONE"),
        _record("o2", eager=False, graph="FULL_AND_PIECEWISE"),
        _record("o3", eager=False, graph="FULL_AND_PIECEWISE"),
    ]
    result = summarize_g07_records(records)
    assert result["pass"]
    assert result["variants"]["o2"]["steady_output_tokens_per_s"]["mean"] == 500.0
    assert result["variants"]["o2"]["first_startup_s"] == 10.0
