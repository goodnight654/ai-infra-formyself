"""Pure quality, log-audit, and aggregation helpers for G08."""

from __future__ import annotations

import hashlib
import re
import statistics
from collections import defaultdict
from typing import Any, Iterable


def extract_speculative_engine_resolution(log_text: str) -> dict[str, Any]:
    """Read the effective draft-model settings from the vLLM engine log."""

    config_lines = [
        line
        for line in log_text.splitlines()
        if "Initializing a V1 LLM engine" in line and "speculative_config=" in line
    ]
    config_line = config_lines[-1] if config_lines else ""
    match = re.search(
        r"speculative_config=SpeculativeConfig\(method='([^']+)', "
        r"model='([^']+)', num_spec_tokens=([0-9]+)\)",
        config_line,
    )
    return {
        "config_line_found": bool(config_line),
        "speculative_enabled": match is not None,
        "method": match.group(1) if match else None,
        "draft_model": match.group(2) if match else None,
        "spec_tokens": int(match.group(3)) if match else None,
        "baseline_none_marker": "speculative_config=None" in config_line,
    }


def compare_request_outputs(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    *,
    expected_completion_tokens: int,
) -> dict[str, Any]:
    """Compare deterministic decoded outputs without hiding missing requests."""

    baseline = {str(row["request_id"]): row for row in baseline_rows}
    candidate = {str(row["request_id"]): row for row in candidate_rows}
    common = sorted(set(baseline) & set(candidate))
    missing_from_candidate = sorted(set(baseline) - set(candidate))
    unexpected_candidate = sorted(set(candidate) - set(baseline))
    mismatches = [
        request_id
        for request_id in common
        if str(baseline[request_id].get("output_text", ""))
        != str(candidate[request_id].get("output_text", ""))
    ]
    token_count_failures = sorted(
        request_id
        for request_id in common
        if int(baseline[request_id].get("completion_tokens", 0))
        != expected_completion_tokens
        or int(candidate[request_id].get("completion_tokens", 0))
        != expected_completion_tokens
    )
    exact_matches = len(common) - len(mismatches)
    denominator = max(len(baseline), len(candidate))
    return {
        "baseline_request_count": len(baseline),
        "candidate_request_count": len(candidate),
        "compared_request_count": len(common),
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / denominator if denominator else None,
        "mismatch_request_ids": mismatches,
        "missing_from_candidate": missing_from_candidate,
        "unexpected_candidate": unexpected_candidate,
        "completion_token_count_failures": token_count_failures,
        "pass": bool(
            denominator
            and exact_matches == denominator
            and not missing_from_candidate
            and not unexpected_candidate
            and not token_count_failures
        ),
    }


def request_output_digest(rows: list[dict[str, Any]]) -> str:
    """Hash ordered request ids and decoded text for compact artifact provenance."""

    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: str(item["request_id"])):
        digest.update(str(row["request_id"]).encode())
        digest.update(b"\0")
        digest.update(str(row.get("output_text", "")).encode())
        digest.update(b"\0")
    return digest.hexdigest()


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


def _acceptance_summary(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    metrics = [run["summary"].get("spec_decode_metrics") for run in runs]
    if all(metric is None for metric in metrics):
        return None
    present = [metric for metric in metrics if metric is not None]
    drafts = sum(int(metric["num_drafts"]) for metric in present)
    draft_tokens = sum(int(metric["num_draft_tokens"]) for metric in present)
    accepted = sum(int(metric["num_accepted_tokens"]) for metric in present)
    positions: dict[int, int] = defaultdict(int)
    for metric in present:
        for position, count in metric["accepted_per_position"].items():
            positions[int(position)] += int(count)
    return {
        "runs_with_metrics": len(present),
        "num_drafts": drafts,
        "num_draft_tokens": draft_tokens,
        "num_accepted_tokens": accepted,
        "acceptance_rate": accepted / draft_tokens if draft_tokens else None,
        "acceptance_length": 1 + accepted / drafts if drafts else None,
        "accepted_per_position": dict(sorted(positions.items())),
        "per_position_acceptance_rates": {
            position: count / drafts if drafts else None
            for position, count in sorted(positions.items())
        },
        "run_acceptance_rate": _metric(
            float(metric["acceptance_rate"])
            for metric in present
            if metric["acceptance_rate"] is not None
        ),
    }


def summarize_g08_records(
    records: list[dict[str, Any]],
    *,
    expected_repeats: int,
    expected_concurrencies: tuple[int, ...],
) -> dict[str, Any]:
    """Aggregate G08 and enforce matrix, counter, and exact-output invariants."""

    by_variant = {str(record["variant"]): record for record in records}
    required = {"baseline", "spec1", "spec3", "spec5"}
    failures: list[str] = []
    if set(by_variant) != required:
        failures.append(
            f"variant set mismatch: expected={sorted(required)} actual={sorted(by_variant)}"
        )

    summaries: dict[str, Any] = {}
    for variant, record in sorted(by_variant.items()):
        runs = list(record.get("runs") or [])
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for run in runs:
            grouped[int(run["concurrency"])].append(run)
        variant_summary: dict[str, Any] = {
            "status": record.get("status"),
            "startup_health_s": record.get("startup_health_s"),
            "run_count": len(runs),
            "lifecycle_peak_memory_bytes": (
                record.get("lifecycle_nvml") or {}
            ).get("peak_memory_bytes"),
            "engine_resolution": record.get("engine_resolution"),
            "concurrencies": {},
        }
        if record.get("status") != "ok":
            failures.append(f"{variant} server record is not ok")

        for concurrency in expected_concurrencies:
            items = grouped.get(concurrency, [])
            if len(items) != expected_repeats:
                failures.append(
                    f"{variant} concurrency={concurrency} expected {expected_repeats} "
                    f"runs, got {len(items)}"
                )
            if not items:
                continue
            acceptance = _acceptance_summary(items)
            quality_total = sum(
                int(run["quality"]["candidate_request_count"]) for run in items
            )
            quality_exact = sum(int(run["quality"]["exact_matches"]) for run in items)
            variant_summary["concurrencies"][str(concurrency)] = {
                "runs": len(items),
                "measured_requests": sum(
                    int(run["summary"]["request_count"]) for run in items
                ),
                "output_tokens_per_s": _metric(
                    run["summary"]["output_tokens_per_s"] for run in items
                ),
                "p95_ttft_ms": _metric(run["summary"]["p95_ttft_ms"] for run in items),
                "p95_itl_ms": _metric(run["summary"]["p95_itl_ms"] for run in items),
                "mean_e2e_ms": _metric(run["summary"]["mean_e2e_ms"] for run in items),
                "acceptance": acceptance,
                "quality": {
                    "compared_requests": quality_total,
                    "exact_matches": quality_exact,
                    "exact_match_rate": (
                        quality_exact / quality_total if quality_total else None
                    ),
                    "all_runs_pass": all(run["quality"]["pass"] for run in items),
                },
            }

            for run in items:
                if int(run["summary"]["failed_requests"]) != 0:
                    failures.append(
                        f"{variant} concurrency={concurrency} repeat={run['repeat']} "
                        "has failed requests"
                    )
                if not run["quality"]["pass"]:
                    failures.append(
                        f"{variant} concurrency={concurrency} repeat={run['repeat']} "
                        "failed deterministic output equivalence"
                    )
                metrics = run["summary"].get("spec_decode_metrics")
                if variant == "baseline" and metrics is not None:
                    failures.append("baseline unexpectedly exposed speculative counters")
                if variant != "baseline":
                    if metrics is None:
                        failures.append(
                            f"{variant} concurrency={concurrency} repeat={run['repeat']} "
                            "missing speculative counters"
                        )
                    elif (
                        int(metrics["num_drafts"]) <= 0
                        or int(metrics["num_draft_tokens"]) <= 0
                        or int(metrics["num_accepted_tokens"]) <= 0
                    ):
                        failures.append(
                            f"{variant} concurrency={concurrency} repeat={run['repeat']} "
                            "has non-positive speculative activity"
                        )

        unexpected = set(grouped) - set(expected_concurrencies)
        if unexpected:
            failures.append(f"{variant} has unexpected concurrencies: {sorted(unexpected)}")

        resolution = record.get("engine_resolution") or {}
        if not resolution.get("config_line_found"):
            failures.append(f"{variant} missing effective engine config log")
        if variant == "baseline":
            if resolution.get("speculative_enabled"):
                failures.append("baseline resolved to speculative decoding")
        else:
            expected_tokens = int(variant.removeprefix("spec"))
            if resolution.get("method") != "draft_model":
                failures.append(f"{variant} did not resolve draft_model method")
            if resolution.get("spec_tokens") != expected_tokens:
                failures.append(f"{variant} resolved speculative-token mismatch")
        summaries[variant] = variant_summary

    return {
        "variants": summaries,
        "validation_failures": failures,
        "pass": not failures,
    }
