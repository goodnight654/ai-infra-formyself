"""Validation and aggregation for the G10 synchronous/asynchronous matrix."""

from __future__ import annotations

import math
import statistics
from typing import Any


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def summarize_g10_records(
    records: list[dict[str, Any]],
    *,
    repeats: int,
    steps: int,
) -> dict[str, Any]:
    failures: list[str] = []
    quality_gate_failures: list[str] = []
    by_mode: dict[str, list[dict[str, Any]]] = {"synchronous": [], "asynchronous_prefetch": []}
    expected_lags = {
        "synchronous": [0] * steps,
        "asynchronous_prefetch": [0] + [1] * (steps - 1),
    }

    for record in records:
        label = f"{record.get('mode')}/repeat-{record.get('repeat')}"
        if record.get("status") != "ok":
            failures.append(f"{label}: status={record.get('status')}: {record.get('error')}")
            continue
        result = record.get("result") or {}
        mode = str(result.get("rollout_schedule"))
        if mode not in by_mode:
            failures.append(f"{label}: unknown rollout schedule {mode}")
            continue
        by_mode[mode].append(result)
        if len(result.get("steps") or []) != steps:
            failures.append(f"{label}: expected {steps} optimizer steps")
        if result.get("policy_lag_sequence") != expected_lags[mode]:
            failures.append(
                f"{label}: lag sequence {result.get('policy_lag_sequence')} != {expected_lags[mode]}"
            )
        if int(result.get("max_observed_policy_lag", -1)) > int(
            result.get("max_policy_lag", -1)
        ):
            failures.append(f"{label}: policy-lag limit exceeded")
        if not result.get("initial_hash_match"):
            failures.append(f"{label}: initial trainer/receiver hash mismatch")
        if int(result.get("prefix_reset_count", -1)) != steps:
            failures.append(f"{label}: prefix cache was not reset once per optimizer step")
        for step in result.get("steps") or []:
            receiver = step.get("receiver_hash") or {}
            expected = step.get("expected_receiver_hash") or {}
            if receiver.get("sha256") != expected.get("sha256"):
                failures.append(f"{label}: receiver hash mismatch at step {step.get('step')}")
            if step.get("behavior_log_probs_source") != "vllm_generation_response":
                failures.append(f"{label}: missing generation-time behavior log-probs")
            for metric in ("loss", "reward_mean", "rollout_tokens_per_s", "update_s"):
                if not math.isfinite(float(step.get(metric, float("nan")))):
                    failures.append(f"{label}: non-finite {metric} at step {step.get('step')}")
        if mode == "synchronous":
            if any(step.get("prefetch") is not None for step in result.get("steps") or []):
                failures.append(f"{label}: synchronous control unexpectedly prefetched")
        else:
            prefetch = [
                step["prefetch"] for step in result.get("steps") or [] if step.get("prefetch")
            ]
            if len(prefetch) != max(0, steps - 1):
                failures.append(f"{label}: missing bounded prefetch records")
            if float(result.get("rollout_trainer_overlap_s", 0.0)) <= 0:
                failures.append(f"{label}: no measured rollout/trainer overlap")
        nvml = record.get("lifecycle_nvml") or {}
        if set(nvml) != {"0", "1"}:
            failures.append(f"{label}: lifecycle NVML evidence must cover physical GPUs 0 and 1")

    for mode, mode_results in by_mode.items():
        if len(mode_results) != repeats:
            failures.append(f"{mode}: expected {repeats} successful repeats, got {len(mode_results)}")

    aggregate: dict[str, Any] = {}
    for mode, mode_results in by_mode.items():
        aggregate[mode] = {
            "successful_repeats": len(mode_results),
            "training_wall_s": _summary([float(item["training_wall_s"]) for item in mode_results]),
            "optimizer_steps_per_s": _summary(
                [float(item["optimizer_steps_per_s"]) for item in mode_results]
            ),
            "rollout_tokens_per_training_wall_s": _summary(
                [float(item["rollout_tokens_per_training_wall_s"]) for item in mode_results]
            ),
            "exact_answer_rate": _summary(
                [float(item["exact_answer_rate"]) for item in mode_results]
            ),
            "reward_mean": _summary([float(item["reward_mean"]) for item in mode_results]),
            "rollout_trainer_overlap_s": _summary(
                [float(item["rollout_trainer_overlap_s"]) for item in mode_results]
            ),
            "peak_allocated_bytes": _summary(
                [float(item["peak_allocated_bytes"]) for item in mode_results]
            ),
        }

    sync = aggregate["synchronous"]
    asynchronous = aggregate["asynchronous_prefetch"]
    comparison: dict[str, Any] = {}
    if sync.get("training_wall_s") and asynchronous.get("training_wall_s"):
        for metric in (
            "training_wall_s",
            "optimizer_steps_per_s",
            "rollout_tokens_per_training_wall_s",
            "exact_answer_rate",
            "reward_mean",
            "peak_allocated_bytes",
        ):
            baseline = float(sync[metric]["mean"])
            candidate = float(asynchronous[metric]["mean"])
            comparison[metric] = {
                "sync_mean": baseline,
                "async_mean": candidate,
                "absolute_delta": candidate - baseline,
                "relative_delta_percent": (
                    (candidate - baseline) / baseline * 100 if baseline else None
                ),
            }
        if comparison["exact_answer_rate"]["absolute_delta"] < -0.10:
            quality_gate_failures.append(
                "asynchronous exact-answer rate regressed by more than 10 points"
            )
        if comparison["reward_mean"]["absolute_delta"] < -0.25:
            quality_gate_failures.append(
                "asynchronous mean reward regressed by more than 0.25"
            )

    matrix_complete = len(records) == 2 * repeats and all(
        len(items) == repeats for items in by_mode.values()
    )
    experiment_complete = matrix_complete and not failures
    return {
        "matrix_complete": matrix_complete,
        "experiment_complete": experiment_complete,
        "aggregate": aggregate,
        "comparison": comparison,
        "validation_failures": failures,
        "quality_gate_failures": quality_gate_failures,
        "deployment_gate_pass": not quality_gate_failures,
        # `pass` means the experiment is structurally valid and complete. A
        # scientifically valid negative deployment result is represented by
        # deployment_gate_pass=false, not by pretending the run itself failed.
        "pass": experiment_complete,
    }


__all__ = ["summarize_g10_records"]
