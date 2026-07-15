#!/usr/bin/env python3
"""Consolidate M1-M5 evidence, render final figures, and stage report inputs."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def _load(path: str) -> dict[str, Any]:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _avg(values: Iterable[float]) -> float:
    values = list(values)
    return mean(values) if values else math.nan


def _serving_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "requests_per_s",
        "input_tokens_per_s",
        "output_tokens_per_s",
        "total_tokens_per_s",
        "goodput_requests_per_s",
        "p50_ttft_ms",
        "p95_ttft_ms",
        "p99_ttft_ms",
        "p50_itl_ms",
        "p95_itl_ms",
        "p99_itl_ms",
        "p50_e2e_ms",
        "p95_e2e_ms",
        "p99_e2e_ms",
        "prompt_cache_hit_rate",
        "failed_requests",
    )
    return {key: summary.get(key) for key in keys}


def _row(
    experiment_id: str,
    category: str,
    variant: str,
    *,
    repetition: int | None = None,
    git_commit: str = "",
    source_artifact: str = "",
    **values: Any,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "category": category,
        "variant": variant,
        "repetition": repetition,
        "git_commit": git_commit,
        "source_artifact": source_artifact,
        **values,
    }


def _benchmark_spec(summary: dict[str, Any]) -> dict[str, Any]:
    benchmark = summary.get("benchmark") or {}
    return {
        "input_len": benchmark.get("input_len"),
        "output_len": benchmark.get("output_len"),
        "concurrency": benchmark.get("concurrency", summary.get("concurrency")),
        "requests": benchmark.get("requests", summary.get("request_count")),
    }


def _stage_sum(step: dict[str, Any]) -> float:
    return (
        float(step.get("rollout_wall_s", 0.0))
        + float(step.get("update_s", 0.0))
        + sum(float(value) for value in step.get("sync", {}).values() if isinstance(value, (int, float)) and value < 1000)
        + sum(float(value) for value in step.get("lifecycle", {}).values())
    )


def _build_rows(
    m1: dict[str, Any],
    m2: dict[str, Any],
    m3: dict[str, Any],
    m4: dict[str, Any],
    m5: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    commit = m5["implementation_commit"]

    for summary in m1["summaries"]:
        rows.append(
            _row(
                "E2",
                "serving",
                summary["config"]["serve"]["parallel_mode"],
                git_commit=m1["git_commit"],
                source_artifact=summary["artifacts"]["summary_json"],
                **_benchmark_spec(summary),
                **_serving_metrics(summary),
            )
        )

    for result in m2["results"]:
        summary = result["benchmark"]
        rows.append(
            _row(
                "E4",
                "serving_router",
                result["router_policy"],
                git_commit=m2["git_commit"],
                source_artifact=summary["artifacts"]["summary_json"],
                **_benchmark_spec(summary),
                **_serving_metrics(summary),
                prefix_owner_hit_rate=result["routing"]["prefix_owner_hit_rate"],
                route_keys_split=result["routing"]["route_keys_split_across_replicas"],
                replica_imbalance=max(result["routing"]["by_replica"].values())
                - min(result["routing"]["by_replica"].values()),
            )
        )

    for variant, mode in m3["modes"].items():
        rows.append(
            _row(
                "M3",
                "training",
                variant,
                git_commit=m3["git_commit"],
                source_artifact="benchmarks/processed/m3_training_summary.json",
                training_tokens_per_s=mode["mean_unique_tokens_per_s"],
                compute_tokens_per_s=mode["mean_compute_tokens_per_s"],
                peak_allocated_bytes=mode["peak_allocated_bytes"],
                peak_reserved_bytes=mode["peak_reserved_bytes"],
                final_loss=mode["losses"][-1],
            )
        )

    e1 = m5["groups"]["e1"]
    for run in e1["runs"]:
        rows.append(
            _row(
                "E1",
                "rl_rollout",
                run["backend"],
                repetition=run["repetition"],
                git_commit=commit,
                source_artifact="benchmarks/processed/m5_experiment_runs.json",
                requests=run["rollouts"],
                output_tokens_per_s=run["tokens_per_s"],
                exact_answer_rate=run["exact_answer_rate"],
                wall_time_s=run["wall_s"],
            )
        )

    for item in m5["groups"]["e3"]["results"]:
        summary = item["summary"]
        rows.append(
            _row(
                "E3",
                "serving_cache",
                f"prefix_{item['variant']}",
                repetition=item["repetition"],
                git_commit=commit,
                source_artifact=summary["artifacts"]["summary_json"],
                prefix_len=item["prefix_len"],
                **_benchmark_spec(summary),
                **_serving_metrics(summary),
            )
        )

    e5 = m5["groups"]["e5"]
    for variant, result in e5["results"].items():
        if result["status"] != "ok":
            rows.append(
                _row(
                    "E5",
                    "serving_kv_precision",
                    variant,
                    git_commit=commit,
                    source_artifact="benchmarks/processed/m5_experiment_runs.json",
                    status=result["status"],
                    note=result.get("error"),
                )
            )
            continue
        exact_rate = _avg(float(item["exact_answer"]) for item in result["quality"])
        comparison = e5["quality_comparisons_to_bf16"].get(variant, {})
        for run in result["benchmark_runs"]:
            summary = run["summary"]
            rows.append(
                _row(
                    "E5",
                    "serving_kv_precision",
                    variant,
                    repetition=run["repetition"],
                    git_commit=commit,
                    source_artifact=summary["artifacts"]["summary_json"],
                    **_benchmark_spec(summary),
                    **_serving_metrics(summary),
                    kv_capacity_tokens=result["capacity"]["gpu_kv_cache_tokens"],
                    available_kv_cache_gib=result["capacity"]["available_kv_cache_gib"],
                    exact_answer_rate=exact_rate,
                    bf16_text_exact_match_rate=comparison.get("text_exact_match_rate", 1.0),
                    mean_logprob_delta=comparison.get(
                        "mean_absolute_logprob_delta_on_aligned_tokens", 0.0
                    ),
                )
            )

    for item in m5["groups"]["e6"]["results"]:
        summary = item["summary"]
        rows.append(
            _row(
                "E6",
                "serving_prefill",
                f"budget_{item['variant']}",
                repetition=item["repetition"],
                git_commit=commit,
                source_artifact=summary["artifacts"]["summary_json"],
                input_len=item["input_len"],
                output_len=32,
                concurrency=item["concurrency"],
                requests=summary["request_count"],
                chunked_prefill=item["chunked_prefill"],
                token_budget=item["token_budget"],
                **_serving_metrics(summary),
            )
        )

    split_steps = m4["split"]["steps"]
    for step in split_steps:
        rows.append(
            _row(
                "E7",
                "rl_placement",
                "split_nccl",
                repetition=step["step"],
                git_commit=m4["implementation_commit"],
                source_artifact="benchmarks/processed/m4_rl_system_summary.json",
                output_tokens_per_s=step["rollout_tokens_per_s"],
                weight_sync_s=step["weight_transfer_s"],
                reward_mean=step["reward_mean"],
                peak_allocated_bytes=m4["split"]["peak_allocated_bytes"],
            )
        )
    colocate_sleep = _load("artifacts/m4/qwen-grpo-colocate-start000000-end000001.json")
    colocate_no_sleep = m5["groups"]["e7"]["result"]
    for variant, run in (
        ("colocate_sleep2", colocate_sleep),
        ("colocate_no_sleep", colocate_no_sleep),
    ):
        step = run["steps"][0]
        rows.append(
            _row(
                "E7",
                "rl_placement",
                variant,
                repetition=1,
                git_commit=run["git_commit"],
                source_artifact=run["result_path"],
                output_tokens_per_s=step["rollout_tokens_per_s"],
                weight_sync_s=step["sync"]["transfer_s"],
                lifecycle_s=sum(step["lifecycle"].values()),
                rl_step_stage_s=_stage_sum(step),
                training_wall_s=run["training_wall_s"],
                reward_mean=step["reward_mean"],
                peak_allocated_bytes=run["peak_allocated_bytes"],
                peak_reserved_bytes=run["peak_reserved_bytes"],
            )
        )

    e8 = m5["groups"]["e8"]
    for item in e8["restarts"]:
        rows.append(
            _row(
                "E8",
                "weight_cache_lifecycle",
                "restart_reload",
                repetition=item["repetition"],
                git_commit=commit,
                source_artifact="benchmarks/processed/m5_experiment_runs.json",
                startup_s=item["time_to_health_s"],
                first_rollout_s=item["first_rollout_s"],
                ready_to_first_result_s=item["ready_to_first_result_s"],
            )
        )
    rows.extend(
        [
            _row(
                "E8",
                "weight_cache_lifecycle",
                "live_nccl",
                git_commit=m4["implementation_commit"],
                source_artifact="benchmarks/processed/m4_rl_system_summary.json",
                weight_sync_s=e8["m4_nccl_transfer_s"],
            ),
            _row(
                "E8",
                "weight_cache_lifecycle",
                "live_ipc",
                git_commit=m4["implementation_commit"],
                source_artifact="benchmarks/processed/m4_rl_system_summary.json",
                weight_sync_s=e8["m4_ipc_transfer_s"],
            ),
        ]
    )

    for item in m5["groups"]["w5"]["runs"]:
        summary = item["summary"]
        rows.append(
            _row(
                "W5",
                "mixed_traffic",
                "50_short_30_long_20_shared",
                repetition=item["repetition"],
                git_commit=commit,
                source_artifact=summary["artifacts"]["summary_json"],
                concurrency=summary["concurrency"],
                requests=summary["request_count"],
                **_serving_metrics(summary),
            )
        )

    all_keys = sorted({key for row in rows for key in row})
    return [{key: row.get(key) for key in all_keys} for row in rows]


def _resolve_artifact(path: str) -> Path:
    artifact = Path(path)
    return artifact if artifact.is_absolute() else ROOT / artifact


def _consolidate_raw_requests(
    output: Path,
    m1: dict[str, Any],
    m2: dict[str, Any],
    m5: dict[str, Any],
) -> dict[str, Any]:
    sources: list[tuple[str, str, int | None, dict[str, Any]]] = []
    for summary in m1["summaries"]:
        sources.append(("E2", summary["config"]["serve"]["parallel_mode"], None, summary))
    for result in m2["results"]:
        sources.append(("E4", result["router_policy"], None, result["benchmark"]))
    for item in m5["groups"]["e3"]["results"]:
        sources.append(
            (
                "E3",
                f"prefix_{item['variant']}_len{item['prefix_len']}_c{item['concurrency']}",
                item["repetition"],
                item["summary"],
            )
        )
    for variant, result in m5["groups"]["e5"]["results"].items():
        for item in result.get("benchmark_runs", []):
            sources.append(("E5", variant, item["repetition"], item["summary"]))
    for item in m5["groups"]["e6"]["results"]:
        sources.append(
            (
                "E6",
                f"budget_{item['variant']}_in{item['input_len']}_c{item['concurrency']}",
                item["repetition"],
                item["summary"],
            )
        )
    for item in m5["groups"]["w5"]["runs"]:
        sources.append(("W5", "mixed", item["repetition"], item["summary"]))

    output.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    lines = 0
    with output.open("w", encoding="utf-8") as target:
        for experiment, variant, repetition, summary in sources:
            source = _resolve_artifact(summary["artifacts"]["requests_jsonl"])
            for line in source.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                row = json.loads(line)
                row.update(
                    {
                        "record_type": "serving_request",
                        "experiment_id": experiment,
                        "variant": variant,
                        "repetition": repetition,
                        "source_jsonl": str(source),
                    }
                )
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
                lines += 1
                counts[experiment] += 1
        for experiment, variant, source_name in (
            ("E7", "split_nccl", "benchmarks/raw/m4_split_rollouts.jsonl"),
            ("E7", "colocate_sleep2", "benchmarks/raw/m4_colocate_rollouts.jsonl"),
            ("E7", "colocate_no_sleep", "benchmarks/raw/m5_colocate_nosleep_rollouts.jsonl"),
        ):
            source = ROOT / source_name
            for line in source.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                row = json.loads(line)
                row.update(
                    {
                        "record_type": "rl_rollout",
                        "experiment_id": experiment,
                        "variant": variant,
                        "source_jsonl": str(source),
                    }
                )
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
                lines += 1
                counts[experiment] += 1
    return {"rows": lines, "by_experiment": dict(sorted(counts.items())), "sources": len(sources) + 3}


def _group_mean(
    rows: list[dict[str, Any]],
    *,
    experiment: str,
    variant: str,
    field: str,
    **filters: Any,
) -> float:
    values = [
        float(row[field])
        for row in rows
        if row["experiment_id"] == experiment
        and row["variant"] == variant
        and row.get(field) is not None
        and all(row.get(key) == value for key, value in filters.items())
    ]
    return _avg(values)


def _render_figures(rows: list[dict[str, Any]], m2: dict[str, Any], m5: dict[str, Any]) -> list[str]:
    plt.style.use("seaborn-v0_8-whitegrid")
    outputs: list[str] = []

    # E1/E2
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
    e1 = m5["groups"]["e1"]["aggregate"]
    names = ["Transformers", "vLLM"]
    values = [e1["transformers"]["mean_tokens_per_s"], e1["vllm"]["mean_tokens_per_s"]]
    errors = [e1["transformers"]["std_tokens_per_s"], e1["vllm"]["std_tokens_per_s"]]
    axes[0].bar(names, values, yerr=errors, capsize=5, color=["#64748b", "#0ea5e9"])
    axes[0].set_title("E1: 8 prompts × 4 generations", weight="bold")
    axes[0].set_ylabel("completion token/s")
    axes[0].text(
        0.5,
        max(values) * 0.90,
        f"{e1['vllm_speedup']:.2f}×",
        ha="center",
    )
    e2 = [row for row in rows if row["experiment_id"] == "E2" and row["concurrency"] == 32]
    axes[1].bar(
        [row["variant"].upper() for row in e2],
        [row["output_tokens_per_s"] for row in e2],
        color=["#22c55e", "#f97316", "#8b5cf6"],
    )
    axes[1].set_title("E2: dual-GPU placement, concurrency 32", weight="bold")
    axes[1].set_ylabel("output token/s")
    fig.suptitle("KVForge final inference backends and placement", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = ROOT / "figures/m5_backend_placement.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(str(path))

    # E3/E4
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    prefixes = [128, 512, 1024, 2048]
    for variant, color in (("prefix_off", "#64748b"), ("prefix_on", "#0ea5e9")):
        values = [
            _group_mean(rows, experiment="E3", variant=variant, field="p95_ttft_ms", prefix_len=p, concurrency=8)
            for p in prefixes
        ]
        axes[0].plot(prefixes, values, marker="o", label=variant, color=color)
    axes[0].set_title("E3: Prefix Cache at concurrency 8", weight="bold")
    axes[0].set_xlabel("shared prefix tokens")
    axes[0].set_ylabel("p95 TTFT (ms)")
    axes[0].legend()
    policies = [result["router_policy"] for result in m2["results"]]
    cache = [result["benchmark"]["prompt_cache_hit_rate"] * 100 for result in m2["results"]]
    axes[1].bar(policies, cache, color=["#64748b", "#f97316", "#8b5cf6"])
    axes[1].set_title("E4: router cache locality", weight="bold")
    axes[1].set_ylabel("prompt cache hit rate (%)")
    axes[1].tick_params(axis="x", rotation=15)
    fig.suptitle("KVForge final cache and routing ablations", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = ROOT / "figures/m5_prefix_routing.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(str(path))

    # E5
    e5 = m5["groups"]["e5"]
    variants = ["bf16", "fp8_default", "fp8_calibrated"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
    capacities = [e5["results"][name]["capacity"]["gpu_kv_cache_tokens"] / 1e6 for name in variants]
    axes[0].bar(variants, capacities, color=["#64748b", "#0ea5e9", "#f97316"])
    axes[0].set_title("E5: measured KV token capacity", weight="bold")
    axes[0].set_ylabel("million tokens")
    exact = [
        _avg(float(item["exact_answer"]) for item in e5["results"][name]["quality"])
        * 100
        for name in variants
    ]
    text_match = [
        100,
        e5["quality_comparisons_to_bf16"]["fp8_default"]["text_exact_match_rate"] * 100,
        e5["quality_comparisons_to_bf16"]["fp8_calibrated"]["text_exact_match_rate"] * 100,
    ]
    x = list(range(3))
    axes[1].bar([i - 0.18 for i in x], exact, width=0.36, label="exact answer")
    axes[1].bar([i + 0.18 for i in x], text_match, width=0.36, label="text match vs BF16")
    axes[1].set_xticks(x, variants)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("quality rate (%)")
    axes[1].set_title("E5: deterministic quality probe", weight="bold")
    axes[1].legend()
    fig.suptitle("KVForge final BF16 / FP8 KV ablation", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = ROOT / "figures/m5_kv_precision.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(str(path))

    # E6
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    input_lengths = [8192, 16384, 32000]
    colors = {"budget_off": "#111827", "budget_2048": "#ef4444", "budget_4096": "#f97316", "budget_8192": "#0ea5e9", "budget_16384": "#22c55e"}
    for variant, color in colors.items():
        ttft = [
            _group_mean(rows, experiment="E6", variant=variant, field="p95_ttft_ms", input_len=value, concurrency=2)
            for value in input_lengths
        ]
        itl = [
            _group_mean(rows, experiment="E6", variant=variant, field="p95_itl_ms", input_len=value, concurrency=2)
            for value in input_lengths
        ]
        axes[0].plot(input_lengths, ttft, marker="o", label=variant, color=color)
        axes[1].plot(input_lengths, itl, marker="o", label=variant, color=color)
    axes[0].set_title("E6: p95 TTFT", weight="bold")
    axes[1].set_title("E6: p95 ITL", weight="bold")
    for axis in axes:
        axis.set_xlabel("input tokens")
        axis.legend(fontsize=8)
    axes[0].set_ylabel("milliseconds")
    axes[1].set_ylabel("milliseconds")
    fig.suptitle("KVForge final chunked-prefill ablation (concurrency 2)", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = ROOT / "figures/m5_chunked_prefill.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(str(path))

    # E7/E8
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
    e7_rows = [row for row in rows if row["experiment_id"] == "E7" and row["variant"].startswith("colocate")]
    axes[0].bar(
        [row["variant"].replace("colocate_", "") for row in e7_rows],
        [row["lifecycle_s"] * 1000 for row in e7_rows],
        color=["#8b5cf6", "#64748b"],
    )
    axes[0].set_title("E7: Colocate lifecycle overhead", weight="bold")
    axes[0].set_ylabel("milliseconds")
    e8 = m5["groups"]["e8"]
    axes[1].bar(
        ["Restart", "NCCL", "IPC"],
        [e8["mean_restart_to_health_s"], e8["m4_nccl_transfer_s"], e8["m4_ipc_transfer_s"]],
        color=["#ef4444", "#22c55e", "#f97316"],
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("seconds (log scale)")
    axes[1].set_title("E8: reload vs live transfer", weight="bold")
    fig.suptitle("KVForge final RL lifecycle ablations", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = ROOT / "figures/m5_rl_lifecycle.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(str(path))

    # W5
    w5 = m5["groups"]["w5"]["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
    repeats = [item["repetition"] + 1 for item in w5]
    axes[0].plot(repeats, [item["summary"]["total_tokens_per_s"] for item in w5], marker="o")
    axes[0].set_title("W5: mixed total throughput", weight="bold")
    axes[0].set_xlabel("repetition")
    axes[0].set_ylabel("total token/s")
    axes[1].plot(repeats, [item["summary"]["p95_ttft_ms"] for item in w5], marker="o", label="TTFT")
    axes[1].plot(repeats, [item["summary"]["p95_e2e_ms"] for item in w5], marker="o", label="E2E")
    axes[1].set_title("W5: mixed tail latency", weight="bold")
    axes[1].set_xlabel("repetition")
    axes[1].set_ylabel("milliseconds")
    axes[1].legend()
    fig.suptitle("KVForge W5 — 50% short, 30% long, 20% shared-prefix", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = ROOT / "figures/m5_mixed_traffic.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(str(path))
    return outputs


def _final_summary(
    rows: list[dict[str, Any]],
    m1: dict[str, Any],
    m2: dict[str, Any],
    m4: dict[str, Any],
    m5: dict[str, Any],
    raw_audit: dict[str, Any],
) -> dict[str, Any]:
    m1_c32 = {
        summary["config"]["serve"]["parallel_mode"]: summary
        for summary in m1["summaries"]
        if summary["benchmark"]["concurrency"] == 32
    }
    e3_c8 = []
    for prefix in (128, 512, 1024, 2048):
        off = _group_mean(rows, experiment="E3", variant="prefix_off", field="p95_ttft_ms", prefix_len=prefix, concurrency=8)
        on = _group_mean(rows, experiment="E3", variant="prefix_on", field="p95_ttft_ms", prefix_len=prefix, concurrency=8)
        hit = _group_mean(rows, experiment="E3", variant="prefix_on", field="prompt_cache_hit_rate", prefix_len=prefix, concurrency=8)
        e3_c8.append(
            {
                "prefix_len": prefix,
                "off_p95_ttft_ms": off,
                "on_p95_ttft_ms": on,
                "relative_ttft_improvement": 1 - on / off,
                "cache_hit_rate": hit,
            }
        )
    e5 = m5["groups"]["e5"]
    e6_32k_c2 = []
    for variant in ("budget_off", "budget_2048", "budget_4096", "budget_8192", "budget_16384"):
        e6_32k_c2.append(
            {
                "variant": variant,
                "p95_ttft_ms": _group_mean(rows, experiment="E6", variant=variant, field="p95_ttft_ms", input_len=32000, concurrency=2),
                "p95_itl_ms": _group_mean(rows, experiment="E6", variant=variant, field="p95_itl_ms", input_len=32000, concurrency=2),
            }
        )
    sleep = m4["sleep_mode"]
    e8 = m5["groups"]["e8"]
    return {
        "schema_version": 1,
        "formal_m5_implementation_commit": m5["implementation_commit"],
        "result_rows": len(rows),
        "raw_requests": raw_audit,
        "e1": m5["groups"]["e1"]["aggregate"],
        "e2_concurrency_32": {
            mode: {
                "output_tokens_per_s": summary["output_tokens_per_s"],
                "p95_ttft_ms": summary["p95_ttft_ms"],
                "p95_itl_ms": summary["p95_itl_ms"],
            }
            for mode, summary in m1_c32.items()
        },
        "e3_concurrency_8": e3_c8,
        "e4": {
            result["router_policy"]: {
                "cache_hit_rate": result["benchmark"]["prompt_cache_hit_rate"],
                "p95_ttft_ms": result["benchmark"]["p95_ttft_ms"],
                "output_tokens_per_s": result["benchmark"]["output_tokens_per_s"],
                "by_replica": result["routing"]["by_replica"],
            }
            for result in m2["results"]
        },
        "e5": {
            variant: {
                "kv_capacity_tokens": result["capacity"]["gpu_kv_cache_tokens"],
                "mean_output_tokens_per_s": _avg(
                    run["summary"]["output_tokens_per_s"]
                    for run in result["benchmark_runs"]
                ),
                "exact_answer_rate": _avg(
                    float(item["exact_answer"]) for item in result["quality"]
                ),
                "text_match_vs_bf16": e5["quality_comparisons_to_bf16"]
                .get(variant, {})
                .get("text_exact_match_rate", 1.0),
            }
            for variant, result in e5["results"].items()
            if result["status"] == "ok"
        },
        "e6_32000_tokens_concurrency_2": e6_32k_c2,
        "e7": {
            "split_mean_rollout_tokens_per_s": m4["split"]["mean_rollout_tokens_per_s"],
            "split_mean_sync_s": m4["split"]["mean_weight_transfer_s"],
            "colocate_sleep_rollout_tokens_per_s": m4["colocate"]["rollout_tokens_per_s"],
            "colocate_ipc_sync_s": m4["colocate"]["weight_transfer_s"],
            "sleep_released_mib": sleep["released_level2_mib"],
            "sleep_level2_switch_s": (
                sleep["latency_s"]["level2_sleep"]
                + sleep["latency_s"]["level2_wake_weights"]
                + sleep["latency_s"]["level2_wake_kv"]
            ),
        },
        "e8": e8,
        "correctness": {
            "m4_all_receiver_hashes_match": m4["correctness"]["direct_receiver_hash_match_all_syncs"],
            "m4_receiver_hash_checks": m4["correctness"]["receiver_hash_checks"],
            "m4_unique_cache_salts": m4["correctness"]["unique_cache_salts"],
            "m4_prefix_resets": m4["correctness"]["prefix_reset_count"],
            "m4_resume_hash_match": m4["correctness"]["resume_trainable_hash_match"],
        },
        "claim_boundaries": [
            "All model-scale measurements use the local Qwen2.5-0.5B snapshot; large-model TP capacity boundaries are reasoned from measured fit/topology, not presented as a 70B benchmark.",
            "Dynamic FP8 scale calculation after synthetic traffic degraded this quality probe and is not accepted as a safe calibrated checkpoint.",
            "Five GRPO updates validate the online system loop, not RL convergence.",
            "Policy-version isolation passed every tested update; universal absence of bugs cannot be proven by a finite run.",
        ],
    }


def main() -> int:
    m1 = _load("benchmarks/processed/m1_placement_summary.json")
    m2 = _load("benchmarks/processed/m2_kv_control_summary.json")
    m3 = _load("benchmarks/processed/m3_training_summary.json")
    m4 = _load("benchmarks/processed/m4_rl_system_summary.json")
    m5 = _load("benchmarks/processed/m5_experiment_runs.json")
    required = {"e1", "e3", "e5", "e6", "e7", "e8", "w5"}
    if set(m5["groups"]) != required:
        raise AssertionError(f"M5 groups mismatch: {set(m5['groups'])} != {required}")
    if m5["implementation_commit"] != "308c0d4d32a907bc33c3efdfbbe4f5d60469b39e":
        raise AssertionError("M5 formal artifact is not bound to the audited implementation commit")
    if any(
        item["summary"]["failed_requests"]
        for group in ("e3", "e6")
        for item in m5["groups"][group]["results"]
    ):
        raise AssertionError("formal M5 serving result contains request failures")

    rows = _build_rows(m1, m2, m3, m4, m5)
    processed = ROOT / "benchmarks/processed/m5_consolidated_rows.json"
    processed.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    raw_audit = _consolidate_raw_requests(
        ROOT / "benchmarks/raw_requests.jsonl", m1, m2, m5
    )
    figures = _render_figures(rows, m2, m5)
    summary = _final_summary(rows, m1, m2, m4, m5, raw_audit)
    summary["figures"] = figures
    summary_path = ROOT / "benchmarks/processed/m5_final_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(processed)
    print(summary_path)
    print(ROOT / "benchmarks/raw_requests.jsonl", raw_audit)
    for figure in figures:
        print(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
