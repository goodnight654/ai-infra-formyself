"""Pure aggregation and log-audit helpers for the G07 vLLM matrix."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from typing import Any, Iterable


def extract_vllm_engine_resolution(log_text: str) -> dict[str, Any]:
    """Extract the effective eager/compile/CUDA-graph state from a vLLM log."""

    config_lines = [
        line
        for line in log_text.splitlines()
        if "Initializing a V1 LLM engine" in line and "compilation_config=" in line
    ]
    config_line = config_lines[-1] if config_lines else ""

    def match(pattern: str) -> str | None:
        found = re.search(pattern, config_line)
        return found.group(1) if found else None

    events = [
        line
        for line in log_text.splitlines()
        if any(
            marker in line
            for marker in (
                "Enforce eager set",
                "torch.compile takes",
                "Graph capturing finished",
                "Capturing CUDA graphs",
                "CUDAGraph capture",
                "Directly load the compiled graph",
                "Directly load AOT compilation",
                "saved AOT compiled function",
                "Dynamo bytecode transform time",
            )
        )
    ]
    if "saved AOT compiled function" in log_text:
        compile_cache_status = "built"
    elif "Directly load the compiled graph" in log_text:
        compile_cache_status = "hit"
    else:
        compile_cache_status = "not_used"
    return {
        "config_line_found": bool(config_line),
        "enforce_eager": (
            match(r"enforce_eager=(True|False)") == "True"
            if match(r"enforce_eager=(True|False)") is not None
            else None
        ),
        "compilation_mode": match(r"'mode': <CompilationMode\.([A-Z_]+):"),
        "cudagraph_mode": match(r"'cudagraph_mode': <CUDAGraphMode\.([A-Z_]+):"),
        "max_cudagraph_capture_size": (
            int(value)
            if (value := match(r"'max_cudagraph_capture_size': ([0-9]+)"))
            else None
        ),
        "compile_cache_status": compile_cache_status,
        "events": events,
    }


def _metric(values: Iterable[float]) -> dict[str, float]:
    numbers = [float(value) for value in values]
    if not numbers:
        raise ValueError("cannot summarize an empty metric")
    return {
        "mean": statistics.fmean(numbers),
        "population_stddev": statistics.pstdev(numbers),
        "min": min(numbers),
        "max": max(numbers),
    }


def summarize_g07_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate successful cold-start rounds and enforce G07 invariants."""

    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_variant[str(record["variant"])].append(record)

    summaries: dict[str, dict[str, Any]] = {}
    for variant, items in sorted(by_variant.items()):
        successful = [item for item in items if item.get("status") == "ok"]
        summary: dict[str, Any] = {
            "rounds": len(items),
            "successful_rounds": len(successful),
        }
        if successful:
            by_round = sorted(successful, key=lambda item: int(item["round"]))
            warm_cache_rounds = by_round[1:]
            summary.update(
                {
                    "first_startup_s": float(by_round[0]["startup_health_s"]),
                    "warm_cache_startup_s": (
                        _metric(item["startup_health_s"] for item in warm_cache_rounds)
                        if warm_cache_rounds
                        else None
                    ),
                    "startup_health_s": _metric(
                        item["startup_health_s"] for item in successful
                    ),
                    "first_request_e2e_ms": _metric(
                        item["first_request"]["p50_e2e_ms"] for item in successful
                    ),
                    "first_request_ttft_ms": _metric(
                        item["first_request"]["p50_ttft_ms"] for item in successful
                    ),
                    "steady_output_tokens_per_s": _metric(
                        item["steady"]["output_tokens_per_s"] for item in successful
                    ),
                    "steady_p95_ttft_ms": _metric(
                        item["steady"]["p95_ttft_ms"] for item in successful
                    ),
                    "steady_p95_itl_ms": _metric(
                        item["steady"]["p95_itl_ms"] for item in successful
                    ),
                    "lifecycle_peak_memory_bytes": _metric(
                        item["lifecycle_nvml"]["peak_memory_bytes"]
                        for item in successful
                    ),
                    "resolved_enforce_eager": sorted(
                        {
                            item["engine_resolution"]["enforce_eager"]
                            for item in successful
                        }
                    ),
                    "resolved_compilation_modes": sorted(
                        {
                            item["engine_resolution"]["compilation_mode"]
                            for item in successful
                        }
                    ),
                    "resolved_cudagraph_modes": sorted(
                        {
                            item["engine_resolution"]["cudagraph_mode"]
                            for item in successful
                        }
                    ),
                    "compile_cache_status_by_round": {
                        str(item["round"]): item["engine_resolution"][
                            "compile_cache_status"
                        ]
                        for item in by_round
                    },
                }
            )
        summaries[variant] = summary

    required = {"eager", "default_graph", "o0", "o2", "o3"}
    failures: list[str] = []
    if set(summaries) != required:
        failures.append(
            f"variant set mismatch: expected={sorted(required)} actual={sorted(summaries)}"
        )
    for variant in sorted(required & set(summaries)):
        summary = summaries[variant]
        if summary["successful_rounds"] != summary["rounds"]:
            failures.append(f"{variant} has failed rounds")
        for item in by_variant[variant]:
            if item.get("status") != "ok":
                continue
            if item["first_request"]["failed_requests"] != 0:
                failures.append(f"{variant} first request failed")
            if item["steady"]["failed_requests"] != 0:
                failures.append(f"{variant} steady requests failed")
            if not item["engine_resolution"]["config_line_found"]:
                failures.append(f"{variant} missing effective engine config log")
        expected_eager = variant == "eager"
        expected_graph = (
            "NONE" if variant in {"eager", "o0"} else "FULL_AND_PIECEWISE"
        )
        if summary.get("resolved_enforce_eager") != [expected_eager]:
            failures.append(f"{variant} resolved eager state mismatch")
        if summary.get("resolved_cudagraph_modes") != [expected_graph]:
            failures.append(f"{variant} resolved CUDA graph state mismatch")
        cache_by_round = summary.get("compile_cache_status_by_round") or {}
        if variant in {"default_graph", "o2", "o3"}:
            if cache_by_round.get("1") != "built":
                failures.append(f"{variant} did not build an isolated cache in round 1")
            if any(
                status != "hit"
                for round_id, status in cache_by_round.items()
                if round_id != "1"
            ):
                failures.append(f"{variant} did not reuse its cache after round 1")
        elif any(status != "not_used" for status in cache_by_round.values()):
            failures.append(f"{variant} unexpectedly used a compile cache")

    return {
        "variants": summaries,
        "validation_failures": failures,
        "pass": not failures,
    }
