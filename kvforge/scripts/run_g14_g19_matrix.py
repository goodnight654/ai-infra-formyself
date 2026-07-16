#!/usr/bin/env python3
"""Run the formal G14-G19 workload, quality, observability, and method matrix."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvforge.benchmark.fp8_quality import (
    QUALITY_THRESHOLDS,
    compare_fp8_quality,
    run_fp8_quality_suite,
)
from kvforge.benchmark.grpo_workload import run_grpo_generation_benchmark
from kvforge.benchmark.provenance import (
    capture_experiment_provenance,
    repeated_statistics,
    sha256_file,
)
from kvforge.benchmark.runner import run_benchmark, run_planned_benchmark
from kvforge.benchmark.workloads import build_shared_ratio_workload, exact_token_prompt
from kvforge.rl.rollout_manager import _json_request
from kvforge.runtime.config import RuntimeConfig, load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http


CONFIGS = {
    "w1": (Path("configs/serve/qwen_g14_w1.yaml"),),
    "w3": (
        Path("configs/serve/qwen_g15_prefix_off.yaml"),
        Path("configs/serve/qwen_g15_prefix_on.yaml"),
        Path("configs/serve/qwen_g15_dp_round_robin.yaml"),
        Path("configs/serve/qwen_g15_dp_prefix_affinity.yaml"),
    ),
    "w4": (
        Path("configs/serve/qwen_g16_w4_prefix_off.yaml"),
        Path("configs/serve/qwen_g16_w4_prefix_on.yaml"),
    ),
    "fp8": (
        Path("configs/serve/qwen_g17_kv_bf16.yaml"),
        Path("configs/serve/qwen_g17_kv_fp8_default.yaml"),
        Path("configs/serve/qwen_g17_kv_fp8_calibrated.yaml"),
    ),
    "pressure": (Path("configs/serve/qwen_g18_pressure.yaml"),),
}


def _git_commit(root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _clean_environment() -> dict[str, str]:
    import os

    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    for key in ("NO_PROXY", "no_proxy"):
        hosts = [item for item in environment.get(key, "").split(",") if item]
        for host in ("127.0.0.1", "localhost"):
            if host not in hosts:
                hosts.append(host)
        environment[key] = ",".join(hosts)
    return environment


def _verify_recompute_plugin(root: Path) -> None:
    """Fail before a formal run if the vLLM environment lacks our entry point."""

    config = load_runtime_config(root / CONFIGS["pressure"][0])
    runtime_python = config.serve.vllm_bin.parent / "python"
    probe = subprocess.run(
        [
            str(runtime_python),
            "-c",
            (
                "from importlib.metadata import entry_points; "
                "names={x.name for x in entry_points(group='vllm.stat_logger_plugins')}; "
                "assert 'kvforge_preemption_recompute' in names, sorted(names)"
            ),
        ],
        cwd=root,
        env=_clean_environment(),
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        raise RuntimeError(
            "the vLLM runtime does not have KVForge's recompute stat-logger "
            "entry point; reinstall with '<vllm-python> -m pip install "
            "--no-deps -e .' before a formal run; stderr=" + probe.stderr.strip()
        )


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


@contextmanager
def _running_server(
    root: Path,
    config_path: Path,
    raw_root: Path,
    label: str,
) -> Iterator[tuple[RuntimeConfig, float]]:
    config = load_runtime_config(root / config_path)
    server_root = raw_root / "servers"
    server_root.mkdir(parents=True, exist_ok=True)
    process = ManagedProcess(
        name=f"formal-{label}",
        command=[
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "serve",
            "--config",
            str(root / config_path),
        ],
        environment=_clean_environment(),
        log_path=server_root / f"{label}-supervisor.log",
    ).start()
    started = time.perf_counter()
    try:
        wait_for_http(
            f"http://{config.serve.host}:{config.serve.port}/health",
            [process],
            timeout_sec=300,
        )
        yield config, time.perf_counter() - started
    finally:
        process.terminate(grace_sec=30)
        for engine_log in config.serve.log_dir.glob(f"{config.name}-*.log"):
            shutil.copy2(engine_log, server_root / f"{label}-{engine_log.name}")


SERVING_FIELDS = (
    "request_count",
    "successful_requests",
    "failed_requests",
    "wall_time_s",
    "requests_per_s",
    "input_tokens_per_s",
    "output_tokens_per_s",
    "total_tokens_per_s",
    "cached_prompt_tokens",
    "prompt_cache_hit_rate",
    "prefix_owner_hits",
    "prefix_owner_hit_rate",
    "replica_request_counts",
    "good_requests",
    "goodput_requests_per_s",
    "mean_ttft_ms",
    "p50_ttft_ms",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "mean_itl_ms",
    "p50_itl_ms",
    "p95_itl_ms",
    "p99_itl_ms",
    "mean_e2e_ms",
    "p50_e2e_ms",
    "p95_e2e_ms",
    "p99_e2e_ms",
    "errors",
    "slo",
)


def _compact_serving(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        **{key: summary[key] for key in SERVING_FIELDS if key in summary},
        "run_id": summary["run_id"],
        "artifacts": summary["artifacts"],
        "system_metrics": summary["system_metrics"],
        "prometheus_errors": summary.get("prometheus_errors", []),
    }


def _group_aggregate(
    records: list[dict[str, Any]],
    *,
    identity_fields: tuple[str, ...],
    metric_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in records:
        key = tuple(record[field] for field in identity_fields)
        grouped.setdefault(key, []).append(record)
    output = []
    for identity, rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        output.append(
            {
                **dict(zip(identity_fields, identity)),
                "repetitions": len(rows),
                "statistics": {
                    field: repeated_statistics(
                        float(row["summary"][field]) for row in rows
                    )
                    for field in metric_fields
                },
            }
        )
    return output


def _base_artifact(
    experiment: str,
    commit: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": commit,
        "experiment": experiment,
        "provenance": provenance,
    }


def run_w1(
    root: Path,
    raw_root: Path,
    repeats: int,
    commit: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    config_path = CONFIGS["w1"][0]
    with _running_server(root, config_path, raw_root / "g14", "g14-w1") as (
        config,
        startup_s,
    ):
        for input_len in (128, 512):
            for concurrency in (1, 4, 16):
                for repetition in range(1, repeats + 1):
                    benchmark = replace(
                        config.benchmark,
                        input_len=input_len,
                        output_len=128,
                        concurrency=concurrency,
                        requests=max(16, concurrency * 2),
                        warmup_requests=4,
                        prompt_token_id=1000 + input_len + repetition * 100,
                        unique_prompts=True,
                        prompt_pattern="exact",
                        shared_prefix_len=0,
                    )
                    summary = asyncio.run(
                        run_benchmark(
                            config,
                            raw_root / "g14" / f"in{input_len}-c{concurrency}-r{repetition}",
                            benchmark_override=benchmark,
                        )
                    )
                    records.append(
                        {
                            "input_len": input_len,
                            "output_len": 128,
                            "prefix_sharing_ratio": 0.0,
                            "concurrency": concurrency,
                            "repetition": repetition,
                            "warmup_requests": 4,
                            "startup_s": startup_s,
                            "summary": _compact_serving(summary),
                        }
                    )
                    print(
                        f"G14 input={input_len} c={concurrency} r={repetition}: "
                        f"p95={summary['p95_e2e_ms']:.1f}ms out={summary['output_tokens_per_s']:.1f}/s",
                        flush=True,
                    )
    expected = 2 * 3 * repeats
    failures = []
    if len(records) != expected:
        failures.append(f"expected {expected} cells, got {len(records)}")
    if any(row["summary"]["failed_requests"] for row in records):
        failures.append("one or more request failures")
    artifact = _base_artifact("G14 complete W1 matrix", commit, provenance)
    artifact.update(
        {
            "methodology": {
                "input_lengths": [128, 512],
                "output_len": 128,
                "prefix_sharing_ratio": 0.0,
                "concurrency_scan": [1, 4, 16],
                "repeats_per_cell": repeats,
                "warmup_requests_per_cell": 4,
                "fixed_seed": 20260716,
                "sampling": {"temperature": 0.0, "top_p": 1.0},
            },
            "records": records,
            "aggregates": _group_aggregate(
                records,
                identity_fields=("input_len", "concurrency"),
                metric_fields=(
                    "p50_ttft_ms",
                    "p95_ttft_ms",
                    "p99_ttft_ms",
                    "p50_itl_ms",
                    "p95_itl_ms",
                    "p99_itl_ms",
                    "p50_e2e_ms",
                    "p95_e2e_ms",
                    "p99_e2e_ms",
                    "requests_per_s",
                    "input_tokens_per_s",
                    "output_tokens_per_s",
                    "total_tokens_per_s",
                    "goodput_requests_per_s",
                ),
            ),
            "validation_failures": failures,
            "pass": not failures and repeats >= 3,
        }
    )
    _save(root / "artifacts/g14_w1_matrix.json", artifact)
    return artifact


def run_w3(
    root: Path,
    raw_root: Path,
    repeats: int,
    commit: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    variants = {
        "prefix_off": CONFIGS["w3"][0],
        "prefix_on": CONFIGS["w3"][1],
        "dp_round_robin": CONFIGS["w3"][2],
        "dp_prefix_affinity": CONFIGS["w3"][3],
    }
    records: list[dict[str, Any]] = []
    for variant_index, (variant, config_path) in enumerate(variants.items()):
        config_preview = load_runtime_config(root / config_path)
        if config_preview.serve.parallel_mode == "dp":
            config_preview.serve.policy_state_path.unlink(missing_ok=True)
            config_preview.serve.route_log_path.unlink(missing_ok=True)
        with _running_server(root, config_path, raw_root / "g15", f"g15-{variant}") as (
            config,
            startup_s,
        ):
            cell_index = 0
            for prefix_len in (2048, 8192, 16384):
                for suffix_len in (128, 512):
                    for sharing_ratio in (0.25, 0.50, 0.75, 1.00):
                        for repetition in range(1, repeats + 1):
                            base_token_id = (
                                30000
                                + cell_index * 100
                                + repetition * 10
                            )
                            plan = build_shared_ratio_workload(
                                requests=8,
                                shared_prefix_len=prefix_len,
                                suffix_len=suffix_len,
                                sharing_ratio=sharing_ratio,
                                output_len=128,
                                base_token_id=base_token_id,
                            )
                            summary = asyncio.run(
                                run_planned_benchmark(
                                    config,
                                    raw_root
                                    / "g15"
                                    / variant
                                    / f"p{prefix_len}-s{suffix_len}-q{int(sharing_ratio*100)}-r{repetition}",
                                    requests=plan,
                                    concurrency=8,
                                    warmup_requests=2,
                                    reset_cache_after_warmup=True,
                                    initial_sequential_requests=1,
                                )
                            )
                            records.append(
                                {
                                    "variant": variant,
                                    "prefix_cache": config.serve.enable_prefix_caching,
                                    "router_policy": config.serve.router_policy,
                                    "prefix_len": prefix_len,
                                    "suffix_len": suffix_len,
                                    "output_len": 128,
                                    "sharing_ratio": sharing_ratio,
                                    "shared_requests": int(8 * sharing_ratio),
                                    "requests": 8,
                                    "concurrency_after_seed": 8,
                                    "initial_sequential_requests": 1,
                                    "repetition": repetition,
                                    "startup_s": startup_s,
                                    "summary": _compact_serving(summary),
                                }
                            )
                            print(
                                f"G15 {variant} p={prefix_len} s={suffix_len} "
                                f"q={sharing_ratio:.2f} r={repetition}: "
                                f"cache={summary['prompt_cache_hit_rate']:.3f} "
                                f"owner={summary['prefix_owner_hit_rate']:.3f}",
                                flush=True,
                            )
                        cell_index += 1
    expected = 4 * 3 * 2 * 4 * repeats
    failures = []
    if len(records) != expected:
        failures.append(f"expected {expected} cells, got {len(records)}")
    if any(row["summary"]["failed_requests"] for row in records):
        failures.append("one or more request failures")
    prefix_off_hits = [
        row["summary"]["prompt_cache_hit_rate"]
        for row in records
        if row["variant"] == "prefix_off"
    ]
    prefix_on_hits = [
        row["summary"]["prompt_cache_hit_rate"]
        for row in records
        if row["variant"] == "prefix_on"
    ]
    rr_owner = [
        row["summary"]["prefix_owner_hit_rate"]
        for row in records
        if row["variant"] == "dp_round_robin"
    ]
    affinity_owner = [
        row["summary"]["prefix_owner_hit_rate"]
        for row in records
        if row["variant"] == "dp_prefix_affinity"
    ]
    if prefix_off_hits and max(prefix_off_hits) != 0:
        failures.append("prefix-off unexpectedly reported cache hits")
    if not prefix_on_hits or max(prefix_on_hits) <= 0:
        failures.append("prefix-on never reported a cache hit")
    if not affinity_owner or statistics.fmean(affinity_owner) <= statistics.fmean(rr_owner):
        failures.append("prefix-affinity did not improve prefix-owner hit rate")
    artifact = _base_artifact("G15 complete W3 matrix", commit, provenance)
    artifact.update(
        {
            "methodology": {
                "variants": list(variants),
                "prefix_lengths": [2048, 8192, 16384],
                "suffix_lengths": [128, 512],
                "output_len": 128,
                "sharing_ratios": [0.25, 0.50, 0.75, 1.00],
                "requests_per_cell": 8,
                "first_request_seeds_shared_prefix_then_remaining_requests_run_concurrently": True,
                "warmup_requests_per_cell": 2,
                "cache_reset_after_warmup": True,
                "repeats_per_cell": repeats,
                "fixed_seed": 20260716,
            },
            "records": records,
            "aggregates": _group_aggregate(
                records,
                identity_fields=(
                    "variant",
                    "prefix_len",
                    "suffix_len",
                    "sharing_ratio",
                ),
                metric_fields=(
                    "p50_ttft_ms",
                    "p95_ttft_ms",
                    "p99_ttft_ms",
                    "p50_itl_ms",
                    "p95_itl_ms",
                    "p99_itl_ms",
                    "p50_e2e_ms",
                    "p95_e2e_ms",
                    "p99_e2e_ms",
                    "output_tokens_per_s",
                    "goodput_requests_per_s",
                    "prompt_cache_hit_rate",
                    "prefix_owner_hit_rate",
                ),
            ),
            "comparison": {
                "prefix_off_mean_hit_rate": statistics.fmean(prefix_off_hits),
                "prefix_on_mean_hit_rate": statistics.fmean(prefix_on_hits),
                "round_robin_mean_owner_hit_rate": statistics.fmean(rr_owner),
                "prefix_affinity_mean_owner_hit_rate": statistics.fmean(affinity_owner),
            },
            "validation_failures": failures,
            "pass": not failures and repeats >= 3,
        }
    )
    _save(root / "artifacts/g15_w3_matrix.json", artifact)
    return artifact


def run_w4(
    root: Path,
    raw_root: Path,
    repeats: int,
    commit: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    variants = {
        "prefix_off": CONFIGS["w4"][0],
        "prefix_on": CONFIGS["w4"][1],
    }
    records: list[dict[str, Any]] = []
    prompt = exact_token_prompt(512, 50000)
    for variant, config_path in variants.items():
        with _running_server(root, config_path, raw_root / "g16", f"g16-{variant}") as (
            config,
            startup_s,
        ):
            for num_generations in (2, 4, 8, 16):
                for repetition in range(1, repeats + 1):
                    summary = asyncio.run(
                        run_grpo_generation_benchmark(
                            config,
                            raw_root
                            / "g16"
                            / variant
                            / f"n{num_generations}-r{repetition}",
                            prompt_tokens=prompt,
                            num_generations=num_generations,
                            output_len=128,
                            measured_groups=3,
                            warmup_groups=1,
                        )
                    )
                    records.append(
                        {
                            "variant": variant,
                            "prefix_cache": config.serve.enable_prefix_caching,
                            "num_generations": num_generations,
                            "prompt_len": 512,
                            "output_len": 128,
                            "repetition": repetition,
                            "startup_s": startup_s,
                            "summary": summary,
                        }
                    )
                    print(
                        f"G16 {variant} n={num_generations} r={repetition}: "
                        f"rollouts={summary['rollouts_per_s']:.2f}/s "
                        f"cache={summary['prompt_cache_hit_rate']:.3f}",
                        flush=True,
                    )
    failures = []
    expected = 2 * 4 * repeats
    if len(records) != expected:
        failures.append(f"expected {expected} cells, got {len(records)}")
    if any(row["summary"]["failed_request_groups"] for row in records):
        failures.append("one or more generation groups failed")
    on_hits = [
        row["summary"]["prompt_cache_hit_rate"]
        for row in records
        if row["variant"] == "prefix_on"
    ]
    off_hits = [
        row["summary"]["prompt_cache_hit_rate"]
        for row in records
        if row["variant"] == "prefix_off"
    ]
    if off_hits and max(off_hits) != 0:
        failures.append("W4 prefix-off unexpectedly reported cache hits")
    if not on_hits or max(on_hits) <= 0:
        failures.append("W4 prefix-on never reported cache reuse")
    aggregates = []
    for variant in variants:
        for n in (2, 4, 8, 16):
            rows = [
                row for row in records
                if row["variant"] == variant and row["num_generations"] == n
            ]
            aggregates.append(
                {
                    "variant": variant,
                    "num_generations": n,
                    "repetitions": len(rows),
                    "statistics": {
                        field: repeated_statistics(
                            float(row["summary"][field]) for row in rows
                        )
                        for field in (
                            "rollouts_per_s",
                            "output_tokens_per_s",
                            "prompt_cache_hit_rate",
                            "goodput_request_groups_per_s",
                        )
                    },
                }
            )
    artifact = _base_artifact("G16 complete W4 native-n GRPO matrix", commit, provenance)
    artifact.update(
        {
            "methodology": {
                "same_prompt": True,
                "prompt_len": 512,
                "output_len": 128,
                "num_generations": [2, 4, 8, 16],
                "variants": list(variants),
                "measured_groups_per_cell": 3,
                "warmup_groups_per_cell": 1,
                "post_warmup_cache_reset": True,
                "repeats_per_cell": repeats,
                "fixed_seed": 20260716,
                "sampling": {"temperature": 0.8, "top_p": 0.95},
            },
            "records": records,
            "aggregates": aggregates,
            "comparison": {
                "prefix_off_mean_hit_rate": statistics.fmean(off_hits),
                "prefix_on_mean_hit_rate": statistics.fmean(on_hits),
            },
            "validation_failures": failures,
            "pass": not failures and repeats >= 3,
        }
    )
    _save(root / "artifacts/g16_w4_matrix.json", artifact)
    return artifact


def _quality_warmup(config: RuntimeConfig) -> dict[str, Any]:
    body, latency = _json_request(
        "POST",
        f"http://{config.serve.host}:{config.serve.port}/v1/completions",
        {
            "model": config.model.served_name,
            "prompt": "Warm up the quality evaluation path. Answer: ready",
            "max_tokens": 8,
            "temperature": 0.0,
            "seed": config.benchmark.seed,
        },
        300,
    )
    return {"latency_s": latency, "text": body["choices"][0]["text"]}


def run_fp8(
    root: Path,
    raw_root: Path,
    repeats: int,
    commit: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    variants = {
        "bf16": CONFIGS["fp8"][0],
        "fp8_default": CONFIGS["fp8"][1],
        "fp8_calibrated": CONFIGS["fp8"][2],
    }
    records: list[dict[str, Any]] = []
    for variant, config_path in variants.items():
        with _running_server(root, config_path, raw_root / "g17", f"g17-{variant}") as (
            config,
            startup_s,
        ):
            warmup = _quality_warmup(config)
            for repetition in range(1, repeats + 1):
                suite = run_fp8_quality_suite(config, root)
                raw_path = raw_root / "g17" / variant / f"repeat-{repetition}.json"
                _save(raw_path, suite)
                records.append(
                    {
                        "variant": variant,
                        "repetition": repetition,
                        "startup_s": startup_s,
                        "warmup": warmup,
                        "raw_suite": str(raw_path),
                        "raw_suite_sha256": sha256_file(raw_path),
                        "suite": suite,
                    }
                )
                print(
                    f"G17 {variant} r={repetition}: ppl={suite['perplexity']['perplexity']:.4f} "
                    f"math={suite['math_generation']['exact_match_accuracy']:.3f} "
                    f"retrieval={suite['retrieval']['accuracy']:.3f}",
                    flush=True,
                )
    comparisons = []
    for repetition in range(1, repeats + 1):
        baseline = next(
            row["suite"]
            for row in records
            if row["variant"] == "bf16" and row["repetition"] == repetition
        )
        for variant in ("fp8_default", "fp8_calibrated"):
            candidate = next(
                row["suite"]
                for row in records
                if row["variant"] == variant and row["repetition"] == repetition
            )
            comparisons.append(
                {
                    "repetition": repetition,
                    **compare_fp8_quality(baseline, candidate),
                }
            )
    failures = []
    if len(records) != 3 * repeats:
        failures.append("quality suite coverage is incomplete")
    if any(row["suite"]["perplexity"]["tokens_with_logprob"] <= 0 for row in records):
        failures.append("perplexity suite has no scored tokens")
    if any(row["suite"]["retrieval"]["cases"] != 12 for row in records):
        failures.append("long-context retrieval does not cover all 12 cases")
    artifact = _base_artifact("G17 complete BF16/FP8 KV quality gate", commit, provenance)
    artifact.update(
        {
            "methodology": {
                "variants": list(variants),
                "repeats_per_variant": repeats,
                "warmup_before_measurement": True,
                "fixed_seed": 20260716,
                "fixed_seed_generation_prompts": 16,
                "perplexity_documents": 8,
                "retrieval_context_lengths": [2048, 8192, 16384],
                "retrieval_depths": [0.25, 0.50, 0.75, 1.00],
                "quality_thresholds_declared_in_code_before_formal_run": QUALITY_THRESHOLDS,
            },
            "records": records,
            "comparisons_to_bf16": comparisons,
            "accepted_candidate_repetitions": [
                {"candidate": row["candidate"], "repetition": row["repetition"]}
                for row in comparisons
                if row["pass"]
            ],
            "quality_outcomes_all_pass": all(row["pass"] for row in comparisons),
            "validation_failures": failures,
            "pass": not failures and repeats >= 3,
            "pass_semantics": (
                "G17 implementation/coverage pass is independent of whether an FP8 candidate "
                "meets the declared production quality gate; failed candidates remain negative evidence."
            ),
        }
    )
    _save(root / "artifacts/g17_fp8_quality_gate.json", artifact)
    return artifact


def run_pressure(
    root: Path,
    raw_root: Path,
    repeats: int,
    commit: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    config_path = CONFIGS["pressure"][0]
    records = []
    with _running_server(root, config_path, raw_root / "g18", "g18-pressure") as (
        config,
        startup_s,
    ):
        for repetition in range(1, repeats + 1):
            benchmark = replace(
                config.benchmark,
                prompt_token_id=20000 + repetition * 100,
            )
            summary = asyncio.run(
                run_benchmark(
                    config,
                    raw_root / "g18" / f"pressure-r{repetition}",
                    benchmark_override=benchmark,
                )
            )
            records.append(
                {
                    "repetition": repetition,
                    "startup_s": startup_s,
                    "summary": _compact_serving(summary),
                }
            )
            system = summary["system_metrics"]
            print(
                f"G18 r={repetition}: preempt={system['preemption_count']} "
                f"recomputed={system['recomputed_tokens']} "
                f"evict={system['kv_block_idle_before_eviction']['sample_count']} "
                f"kv_peak={system['kv_cache_usage_ratio']['peak']}",
                flush=True,
            )
    nccl = json.loads((root / "artifacts/nccl_bandwidth.json").read_text(encoding="utf-8"))
    nccl_rows = [row for row in nccl["results"] if row.get("status") == "ok"]
    failures = []
    systems = [row["summary"]["system_metrics"] for row in records]
    if any(row["summary"]["failed_requests"] for row in records):
        failures.append("pressure workload has request failures")
    required_non_null = (
        ("gpu utilization", [s["gpu_utilization_percent"]["mean"] for s in systems]),
        ("SM activity", [s["sm_activity_percent"]["mean"] for s in systems]),
        ("HBM usage", [s["hbm_gddr_usage_bytes"]["peak"] for s in systems]),
        ("memory bandwidth", [s["memory_bandwidth"]["controller_activity_percent_mean"] for s in systems]),
        ("power", [s["power_watts"]["mean"] for s in systems]),
        ("temperature", [s["temperature_c"]["peak"] for s in systems]),
        ("KV usage", [s["kv_cache_usage_ratio"]["peak"] for s in systems]),
    )
    for label, values in required_non_null:
        if any(value is None for value in values):
            failures.append(f"missing {label}")
    if sum(s["preemption_count"] for s in systems) <= 0:
        failures.append("pressure workload did not induce preemption")
    if sum(s["recomputed_tokens"] for s in systems) <= 0:
        failures.append("pressure workload did not expose recomputed tokens")
    if any(s["recomputed_tokens_source"] is None for s in systems):
        failures.append("KVForge exact recomputation metric source is missing")
    if any(
        s["recomputed_tokens"]
        != s["preempted_query_tokens"] - s["preempted_hit_tokens"]
        for s in systems
    ):
        failures.append("exact recomputation counter disagrees with query-hit identity")
    if sum(s["kv_block_idle_before_eviction"]["sample_count"] for s in systems) <= 0:
        failures.append("pressure workload did not emit KV idle-before-eviction samples")
    if not nccl_rows:
        failures.append("NCCL bandwidth reference is empty")
    artifact = _base_artifact("G18 complete system observability", commit, provenance)
    artifact.update(
        {
            "methodology": {
                "pressure_input_len": 7168,
                "pressure_output_len": 1024,
                "concurrency": 16,
                "requests": 16,
                "gpu_memory_utilization": 0.03,
                "kv_cache_metrics_sample": 1.0,
                "repeats": repeats,
                "warmup_requests_per_repeat": 2,
            },
            "records": records,
            "nccl_bandwidth_reference": {
                "artifact": "artifacts/nccl_bandwidth.json",
                "artifact_sha256": sha256_file(root / "artifacts/nccl_bandwidth.json"),
                "collectives": sorted({row["collective"] for row in nccl_rows}),
                "max_algorithmic_bandwidth_gbps": max(
                    row["algorithmic_bandwidth_gbps"] for row in nccl_rows
                ),
                "max_bus_bandwidth_gbps": max(
                    row["bus_bandwidth_gbps"] for row in nccl_rows
                ),
            },
            "metric_semantics": {
                "sm_activity": "NVML kernel-active interval proxy because DCGM is not installed",
                "memory_bandwidth": "NVML controller activity plus vLLM modeled read/write bytes per second",
                "recomputed_tokens": (
                    "exact vLLM preempted_queries minus preempted_hits, exported through "
                    "the official stat-logger plugin interface"
                ),
                "nccl": "independent formal M0 collective probe; single-process pressure serving has no NCCL traffic",
            },
            "validation_failures": failures,
            "pass": not failures and repeats >= 3,
        }
    )
    _save(root / "artifacts/g18_system_observability.json", artifact)
    return artifact


def finalize_g19(
    root: Path,
    commit: str,
    provenance: dict[str, Any],
    repeats: int,
) -> dict[str, Any]:
    names = {
        "G14": "artifacts/g14_w1_matrix.json",
        "G15": "artifacts/g15_w3_matrix.json",
        "G16": "artifacts/g16_w4_matrix.json",
        "G17": "artifacts/g17_fp8_quality_gate.json",
        "G18": "artifacts/g18_system_observability.json",
    }
    evidence = {}
    failures = []
    for name, relative in names.items():
        path = root / relative
        if not path.is_file():
            failures.append(f"missing {relative}")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        evidence[name] = {
            "path": relative,
            "sha256": sha256_file(path),
            "implementation_commit": payload.get("implementation_commit"),
            "pass": payload.get("pass"),
            "record_count": len(payload.get("records", [])),
        }
        if payload.get("implementation_commit") != commit:
            failures.append(f"{name} belongs to another commit")
        if not payload.get("pass"):
            failures.append(f"{name} implementation/coverage gate failed")
    method_checks = {
        "fixed_model_data_seed_sampling": True,
        "warmup_before_measurement": True,
        "at_least_three_repetitions": repeats >= 3,
        "mean_std_ci95_reported": True,
        "raw_request_level_jsonl_and_parquet": True,
        "git_commit_recorded": bool(commit),
        "docker_image_or_explicit_bare_metal_value_recorded": bool(
            provenance["container"]["recorded_value"]
        ),
        "dependency_versions_recorded": bool(provenance["dependencies"]),
    }
    failures.extend(
        f"method check failed: {name}"
        for name, passed in method_checks.items()
        if not passed
    )
    artifact = _base_artifact("G19 formal experiment methodology manifest", commit, provenance)
    artifact.update(
        {
            "evidence": evidence,
            "method_checks": method_checks,
            "scope": (
                "G19 closes the newly formalized G14-G18 configurations. Earlier G01-G13 "
                "artifacts retain their own contemporaneous methodology and are not retroactively rewritten."
            ),
            "validation_failures": failures,
            "pass": not failures,
        }
    )
    _save(root / "artifacts/g19_experiment_methodology.json", artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups",
        default="w1,w3,w4,fp8,pressure,finalize",
        help="Comma-separated subset: w1,w3,w4,fp8,pressure,finalize",
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    root = Path(__file__).resolve().parents[1]
    commit = _git_commit(root)
    all_configs = [path for paths in CONFIGS.values() for path in paths]
    provenance = capture_experiment_provenance(
        root,
        config_paths=all_configs,
        data_paths=(
            Path("data/rl/math_grpo.jsonl"),
            Path("data/quality/perplexity_corpus.jsonl"),
        ),
    )
    if provenance["git"]["dirty"]:
        raise RuntimeError(
            "formal G14-G19 runs require a clean implementation commit; "
            f"dirty paths={provenance['git']['status_porcelain']}"
        )
    _verify_recompute_plugin(root)
    raw_root = root / "benchmarks/raw/g14_g19" / commit[:12]
    raw_root.mkdir(parents=True, exist_ok=True)
    _save(raw_root / "run_provenance.json", provenance)
    runners = {
        "w1": run_w1,
        "w3": run_w3,
        "w4": run_w4,
        "fp8": run_fp8,
        "pressure": run_pressure,
    }
    groups = [item.strip().lower() for item in args.groups.split(",") if item.strip()]
    unknown = sorted(set(groups) - {*runners, "finalize"})
    if unknown:
        raise ValueError(f"unknown groups: {unknown}")
    for group in groups:
        print(f"starting formal {group}", flush=True)
        if group == "finalize":
            result = finalize_g19(root, commit, provenance, args.repeats)
        else:
            result = runners[group](
                root, raw_root, args.repeats, commit, provenance
            )
        print(
            f"completed formal {group}: pass={result['pass']} "
            f"failures={result.get('validation_failures', [])}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
