#!/usr/bin/env python3
"""Run the missing M5 E1/E3/E5/E6/E7/E8 and W5 experiments."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Iterator

from kvforge.benchmark.runner import (
    run_benchmark,
    run_planned_benchmark,
    with_benchmark_overrides,
)
from kvforge.benchmark.workloads import build_mixed_workload
from kvforge.rl.data import load_rl_examples
from kvforge.rl.rewards import extract_answer
from kvforge.rl.rollout_manager import (
    TransformersRolloutBackend,
    VLLMRolloutBackend,
    _json_request,
)
from kvforge.runtime.config import RuntimeConfig, load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http


def _git_commit(root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _clean_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    for key in ("NO_PROXY", "no_proxy"):
        hosts = [value for value in environment.get(key, "").split(",") if value]
        for host in ("127.0.0.1", "localhost"):
            if host not in hosts:
                hosts.append(host)
        environment[key] = ",".join(hosts)
    return environment


@contextmanager
def _running_server(
    root: Path,
    config_path: Path,
    label: str,
    raw_root: Path,
) -> Iterator[tuple[RuntimeConfig, float]]:
    config = load_runtime_config(root / config_path)
    server_root = raw_root / "servers"
    server_root.mkdir(parents=True, exist_ok=True)
    process = ManagedProcess(
        name=f"m5-{label}",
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
            timeout_sec=240,
        )
        startup_s = time.perf_counter() - started
        yield config, startup_s
    finally:
        process.terminate(grace_sec=25)
        engine_log = (
            config.serve.log_dir / f"{config.name}-{config.serve.parallel_mode}.log"
        )
        if engine_log.is_file():
            shutil.copy2(engine_log, server_root / f"{label}-engine.log")
        time.sleep(1)


def _reset_prefix_cache(config: RuntimeConfig) -> float:
    _, latency = _json_request(
        "POST",
        f"http://{config.serve.host}:{config.serve.port}/reset_prefix_cache",
        {},
        60,
    )
    return latency


def _gpu_memory_mib() -> dict[str, int]:
    import pynvml

    pynvml.nvmlInit()
    try:
        return {
            str(index): int(
                pynvml.nvmlDeviceGetMemoryInfo(
                    pynvml.nvmlDeviceGetHandleByIndex(index)
                ).used
                / 1024**2
            )
            for index in range(pynvml.nvmlDeviceGetCount())
        }
    finally:
        pynvml.nvmlShutdown()


def _rollout_measurement(
    backend: Any,
    prompts: list[str],
    references: list[str],
    *,
    repetition: int,
    name: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    rollouts = backend.generate(
        prompts,
        num_generations=4,
        max_tokens=24,
        temperature=0.9,
        top_p=0.95,
        seed=20260715 + repetition * 100,
        cache_salt=f"m5-e1-{name}-{repetition}",
    )
    wall_s = time.perf_counter() - started
    tokens = sum(item.completion_tokens for item in rollouts)
    exact = sum(
        extract_answer(item.completion) == extract_answer(references[item.prompt_index])
        for item in rollouts
    )
    return {
        "backend": name,
        "repetition": repetition,
        "prompts": len(prompts),
        "num_generations": 4,
        "rollouts": len(rollouts),
        "completion_tokens": tokens,
        "wall_s": wall_s,
        "tokens_per_s": tokens / wall_s,
        "exact_answer_rate": exact / len(rollouts),
        "sample_outputs": [item.completion for item in rollouts[:4]],
    }


def _run_e1(root: Path, raw_root: Path) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    examples = load_rl_examples(root / "data/rl/math_grpo.jsonl")[:8]
    prompts = [item.prompt for item in examples]
    references = [item.reference for item in examples]
    config_path = Path("configs/serve/qwen_m5_rollout.yaml")
    with _running_server(root, config_path, "e1-rollout", raw_root) as (config, startup_s):
        torch.cuda.set_device(0)
        load_started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(
            config.model.path, local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.model.path, local_files_only=True, dtype=torch.bfloat16
        ).to("cuda:0")
        model.eval()
        transformers_load_s = time.perf_counter() - load_started
        transformers_backend = TransformersRolloutBackend(model, tokenizer, torch.device("cuda:0"))
        vllm_backend = VLLMRolloutBackend(
            f"http://{config.serve.host}:{config.serve.port}",
            config.model.served_name,
        )
        # Warm the complete concurrent shape twice. A one-prompt warmup does not
        # initialize vLLM's eight-request continuous batch and produced a large
        # first-measurement outlier during the pre-formal smoke run.
        for warmup_repetition in (-2, -1):
            _rollout_measurement(
                transformers_backend,
                prompts,
                references,
                repetition=warmup_repetition,
                name="transformers",
            )
            _rollout_measurement(
                vllm_backend,
                prompts,
                references,
                repetition=warmup_repetition,
                name="vllm",
            )
        memory_after_load_mib = _gpu_memory_mib()
        runs: list[dict[str, Any]] = []
        for repetition in range(5):
            runs.append(
                _rollout_measurement(
                    transformers_backend,
                    prompts,
                    references,
                    repetition=repetition,
                    name="transformers",
                )
            )
            runs.append(
                _rollout_measurement(
                    vllm_backend,
                    prompts,
                    references,
                    repetition=repetition,
                    name="vllm",
                )
            )
        del model, tokenizer, transformers_backend
        gc.collect()
        torch.cuda.empty_cache()
    aggregate: dict[str, Any] = {}
    for backend in ("transformers", "vllm"):
        values = [row["tokens_per_s"] for row in runs if row["backend"] == backend]
        aggregate[backend] = {
            "mean_tokens_per_s": mean(values),
            "median_tokens_per_s": median(values),
            "std_tokens_per_s": pstdev(values),
        }
    aggregate["vllm_speedup"] = (
        aggregate["vllm"]["mean_tokens_per_s"]
        / aggregate["transformers"]["mean_tokens_per_s"]
    )
    return {
        "experiment": "E1 Transformers generate vs vLLM rollout",
        "server_startup_s": startup_s,
        "transformers_load_s": transformers_load_s,
        "memory_after_load_mib": memory_after_load_mib,
        "runs": runs,
        "aggregate": aggregate,
        "comparison_boundary": "Both project backends process 8 prompts sequentially and batch four generations per prompt; this isolates the implemented GRPO rollout path, not an idealized global continuous-batching client.",
    }


def _run_e3(root: Path, raw_root: Path) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for variant in ("off", "on"):
        path = Path(f"configs/serve/qwen_m5_prefix_{variant}.yaml")
        with _running_server(root, path, f"e3-prefix-{variant}", raw_root) as (config, startup_s):
            for prefix_len in (128, 512, 1024, 2048):
                for concurrency in (1, 8):
                    for repetition in range(2):
                        reset_s = _reset_prefix_cache(config)
                        benchmark = replace(
                            config.benchmark,
                            input_len=prefix_len + 128,
                            output_len=32,
                            concurrency=concurrency,
                            requests=16,
                            warmup_requests=0,
                            prompt_pattern="shared_prefix",
                            shared_prefix_len=prefix_len,
                            prefix_groups=2,
                            unique_prompts=True,
                        )
                        summary = asyncio.run(
                            run_benchmark(
                                config,
                                raw_root / "e3" / variant,
                                benchmark_override=benchmark,
                            )
                        )
                        if summary["failed_requests"]:
                            raise RuntimeError(f"E3 failed requests: {summary['errors']}")
                        results.append(
                            {
                                "variant": variant,
                                "prefix_len": prefix_len,
                                "input_len": prefix_len + 128,
                                "concurrency": concurrency,
                                "repetition": repetition,
                                "startup_s": startup_s,
                                "pre_run_reset_s": reset_s,
                                "summary": summary,
                            }
                        )
                        print(
                            f"E3 {variant} prefix={prefix_len} c={concurrency} r={repetition}: "
                            f"cache={summary['prompt_cache_hit_rate']:.3f} "
                            f"p95_ttft={summary['p95_ttft_ms']:.1f}ms",
                            flush=True,
                        )
    return {
        "experiment": "E3 Prefix Cache Off vs On",
        "results": results,
        "controlled": {
            "suffix_len": 128,
            "prefix_groups": 2,
            "requests_per_run": 16,
            "repetitions": 2,
            "cache_reset_before_every_run": True,
        },
    }


def _parse_capacity(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    memory = re.findall(r"Available KV cache memory:\s*([0-9.]+) GiB", text)
    tokens = re.findall(r"GPU KV cache size:\s*([0-9,]+) tokens", text)
    if not memory or not tokens:
        raise RuntimeError(f"KV capacity lines missing from {log_path}")
    return {
        "available_kv_cache_gib": float(memory[-1]),
        "gpu_kv_cache_tokens": int(tokens[-1].replace(",", "")),
        "source_log": str(log_path),
    }


def _quality_probe(config: RuntimeConfig, root: Path) -> list[dict[str, Any]]:
    examples = load_rl_examples(root / "data/rl/math_grpo.jsonl")
    output: list[dict[str, Any]] = []
    for index, example in enumerate(examples):
        payload = {
            "model": config.model.served_name,
            "prompt": example.prompt,
            "max_tokens": 24,
            "temperature": 0.0,
            "seed": 20260715 + index,
            "logprobs": 1,
            "return_token_ids": True,
        }
        body, latency_s = _json_request(
            "POST",
            f"http://{config.serve.host}:{config.serve.port}/v1/completions",
            payload,
            300,
        )
        choice = body["choices"][0]
        logprobs = choice.get("logprobs") or {}
        output.append(
            {
                "index": index,
                "reference": example.reference,
                "text": choice["text"],
                "token_ids": choice.get("token_ids") or [],
                "token_logprobs": logprobs.get("token_logprobs") or [],
                "exact_answer": extract_answer(choice["text"])
                == extract_answer(example.reference),
                "latency_s": latency_s,
            }
        )
    return output


def _quality_comparison(
    baseline: list[dict[str, Any]], variant: list[dict[str, Any]]
) -> dict[str, Any]:
    exact_text = [left["text"] == right["text"] for left, right in zip(baseline, variant)]
    exact_tokens = [
        left["token_ids"] == right["token_ids"] for left, right in zip(baseline, variant)
    ]
    deltas: list[float] = []
    aligned_prompts = 0
    for left, right, aligned in zip(baseline, variant, exact_tokens):
        if not aligned:
            continue
        left_probs = left["token_logprobs"]
        right_probs = right["token_logprobs"]
        pairs = [
            (float(a), float(b))
            for a, b in zip(left_probs, right_probs)
            if a is not None and b is not None and math.isfinite(float(a)) and math.isfinite(float(b))
        ]
        if pairs:
            aligned_prompts += 1
            deltas.extend(abs(a - b) for a, b in pairs)
    return {
        "prompts": len(baseline),
        "text_exact_match_rate": sum(exact_text) / len(exact_text),
        "token_exact_match_rate": sum(exact_tokens) / len(exact_tokens),
        "aligned_logprob_prompts": aligned_prompts,
        "mean_absolute_logprob_delta_on_aligned_tokens": mean(deltas) if deltas else None,
        "max_absolute_logprob_delta_on_aligned_tokens": max(deltas) if deltas else None,
        "baseline_exact_answer_rate": mean(float(row["exact_answer"]) for row in baseline),
        "variant_exact_answer_rate": mean(float(row["exact_answer"]) for row in variant),
    }


def _run_e5(root: Path, raw_root: Path) -> dict[str, Any]:
    variants = {
        "bf16": Path("configs/serve/qwen_m5_kv_bf16.yaml"),
        "fp8_default": Path("configs/serve/qwen_m5_kv_fp8_default.yaml"),
        "fp8_calibrated": Path("configs/serve/qwen_m5_kv_fp8_calibrated.yaml"),
    }
    results: dict[str, Any] = {}
    quality: dict[str, list[dict[str, Any]]] = {}
    for name, path in variants.items():
        try:
            with _running_server(root, path, f"e5-{name}", raw_root) as (config, startup_s):
                benchmark_runs = []
                for repetition in range(2):
                    summary = asyncio.run(
                        run_benchmark(config, raw_root / "e5" / name)
                    )
                    if summary["failed_requests"]:
                        raise RuntimeError(f"E5 failed requests: {summary['errors']}")
                    benchmark_runs.append({"repetition": repetition, "summary": summary})
                quality[name] = _quality_probe(config, root)
                engine_log = config.serve.log_dir / f"{config.name}-single.log"
                results[name] = {
                    "status": "ok",
                    "startup_s": startup_s,
                    "capacity": _parse_capacity(engine_log),
                    "benchmark_runs": benchmark_runs,
                    "quality": quality[name],
                }
        except Exception as exc:
            results[name] = {
                "status": "unsupported_or_failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"E5 {name} boundary: {results[name]['error']}", flush=True)
    comparisons = {
        name: _quality_comparison(quality["bf16"], probes)
        for name, probes in quality.items()
        if name != "bf16" and "bf16" in quality
    }
    return {
        "experiment": "E5 BF16 vs FP8 default/dynamic scales",
        "results": results,
        "quality_comparisons_to_bf16": comparisons,
        "calibration_semantics": "vLLM --calculate-kv-scales dynamically derives k/v scales; without it and without checkpoint scales, vLLM defaults to scale 1.0.",
    }


def _run_e6(root: Path, raw_root: Path) -> dict[str, Any]:
    variants = {
        "off": Path("configs/serve/qwen_m5_chunk_off.yaml"),
        "2048": Path("configs/serve/qwen_m5_chunk_2048.yaml"),
        "4096": Path("configs/serve/qwen_m5_chunk_4096.yaml"),
        "8192": Path("configs/serve/qwen_m5_chunk_8192.yaml"),
        "16384": Path("configs/serve/qwen_m5_chunk_16384.yaml"),
    }
    results: list[dict[str, Any]] = []
    for name, path in variants.items():
        with _running_server(root, path, f"e6-chunk-{name}", raw_root) as (config, startup_s):
            for input_len in (8192, 16384, 32000):
                for concurrency in (1, 2):
                    for repetition in range(2):
                        benchmark = with_benchmark_overrides(
                            config.benchmark,
                            input_len=input_len,
                            output_len=32,
                            concurrency=concurrency,
                            requests=max(2, concurrency * 2),
                        )
                        summary = asyncio.run(
                            run_benchmark(
                                config,
                                raw_root / "e6" / name,
                                benchmark_override=benchmark,
                            )
                        )
                        if summary["failed_requests"]:
                            raise RuntimeError(f"E6 failed requests: {summary['errors']}")
                        results.append(
                            {
                                "variant": name,
                                "chunked_prefill": config.serve.enable_chunked_prefill,
                                "token_budget": config.serve.max_num_batched_tokens,
                                "input_len": input_len,
                                "concurrency": concurrency,
                                "repetition": repetition,
                                "startup_s": startup_s,
                                "summary": summary,
                            }
                        )
                        print(
                            f"E6 {name} in={input_len} c={concurrency} r={repetition}: "
                            f"p95_ttft={summary['p95_ttft_ms']:.1f} "
                            f"itl={summary['p95_itl_ms']:.1f}ms",
                            flush=True,
                        )
    return {
        "experiment": "E6 Chunked Prefill Off vs token budgets",
        "results": results,
        "model_context_boundary": "The local Qwen snapshot is exercised at 8K, 16K and 32K (32,000 input tokens + 32 output); 32,768 is the configured maximum.",
    }


def _run_w5(root: Path, raw_root: Path) -> dict[str, Any]:
    path = Path("configs/serve/qwen_m5_mixed.yaml")
    requests = build_mixed_workload(20)
    runs = []
    with _running_server(root, path, "w5-mixed", raw_root) as (config, startup_s):
        for repetition in range(3):
            reset_s = _reset_prefix_cache(config)
            summary = asyncio.run(
                run_planned_benchmark(
                    config,
                    raw_root / "w5",
                    requests=requests,
                    concurrency=8,
                    warmup_requests=3,
                )
            )
            if summary["failed_requests"]:
                raise RuntimeError(f"W5 failed requests: {summary['errors']}")
            runs.append(
                {
                    "repetition": repetition,
                    "pre_run_reset_s": reset_s,
                    "summary": summary,
                }
            )
    return {
        "experiment": "W5 mixed 50% short, 30% long, 20% shared-prefix",
        "startup_s": startup_s,
        "runs": runs,
    }


def _run_e7(root: Path, raw_root: Path) -> dict[str, Any]:
    policy = root / "artifacts/m5_colocate_nosleep_policy.json"
    replay = root / "benchmarks/raw/m5_colocate_nosleep_rollouts.jsonl"
    result = root / "artifacts/m5/qwen-grpo-colocate-nosleep-start000000-end000001.json"
    checkpoint = root / "outputs/m5/qwen-grpo-colocate-nosleep"
    policy.unlink(missing_ok=True)
    replay.unlink(missing_ok=True)
    result.unlink(missing_ok=True)
    shutil.rmtree(checkpoint, ignore_errors=True)
    with _running_server(
        root,
        Path("configs/serve/qwen_m5_colocate_server.yaml"),
        "e7-colocate-nosleep",
        raw_root,
    ) as (_, startup_s):
        log_path = raw_root / "e7" / "colocate-nosleep-trainer.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "kvforge.cli.main",
                    "rl",
                    "--algorithm",
                    "grpo",
                    "--config",
                    "configs/rl/qwen_grpo_colocate_nosleep.yaml",
                    "--max-steps",
                    "1",
                ],
                cwd=root,
                env={**_clean_environment(), "CUDA_VISIBLE_DEVICES": "0"},
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        if completed.returncode:
            raise RuntimeError(f"E7 trainer failed with {completed.returncode}; log={log_path}")
    payload = json.loads(result.read_text(encoding="utf-8"))
    return {
        "experiment": "E7 Colocate without sleep",
        "server_startup_s": startup_s,
        "result": payload,
        "source_log": str(log_path),
    }


def _run_e8(root: Path, raw_root: Path) -> dict[str, Any]:
    restarts: list[dict[str, Any]] = []
    path = Path("configs/serve/qwen_m5_rollout.yaml")
    prompt = "Respond with exactly one XML tag: <answer>NUMBER</answer>\nProblem: 2 + 3\nAnswer:"
    for repetition in range(3):
        with _running_server(root, path, f"e8-restart-{repetition}", raw_root) as (config, startup_s):
            backend = VLLMRolloutBackend(
                f"http://{config.serve.host}:{config.serve.port}", config.model.served_name
            )
            first = _rollout_measurement(
                backend,
                [prompt],
                ["5"],
                repetition=repetition,
                name="restart_first_rollout",
            )
            restarts.append(
                {
                    "repetition": repetition,
                    "time_to_health_s": startup_s,
                    "first_rollout_s": first["wall_s"],
                    "ready_to_first_result_s": startup_s + first["wall_s"],
                    "sample_output": first["sample_outputs"][0],
                }
            )
    m4 = json.loads(
        (root / "benchmarks/processed/m4_rl_system_summary.json").read_text(encoding="utf-8")
    )
    reload_mean = mean(row["time_to_health_s"] for row in restarts)
    nccl = m4["split"]["mean_weight_transfer_s"]
    ipc = m4["colocate"]["weight_transfer_s"]
    return {
        "experiment": "E8 process restart/reload vs live weight transfer",
        "restarts": restarts,
        "mean_restart_to_health_s": reload_mean,
        "mean_restart_to_first_result_s": mean(
            row["ready_to_first_result_s"] for row in restarts
        ),
        "m4_nccl_transfer_s": nccl,
        "m4_ipc_transfer_s": ipc,
        "restart_over_nccl_transfer_ratio": reload_mean / nccl,
        "restart_over_ipc_transfer_ratio": reload_mean / ipc,
        "cache_semantics": "A process restart discards all KV state. Live transfer avoids reload and uses receiver hash + versioned salt + explicit reset.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups",
        default="e1,e3,e5,e6,w5,e7,e8",
        help="Comma-separated subset of e1,e3,e5,e6,w5,e7,e8",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/processed/m5_experiment_runs.json"),
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    raw_root = root / "benchmarks/raw/m5"
    raw_root.mkdir(parents=True, exist_ok=True)
    output = args.output if args.output.is_absolute() else root / args.output
    if output.is_file():
        payload = json.loads(output.read_text(encoding="utf-8"))
    else:
        payload = {
            "schema_version": 1,
            "implementation_commit": _git_commit(root),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "groups": {},
        }
    current_commit = _git_commit(root)
    if payload["implementation_commit"] != current_commit:
        raise RuntimeError(
            "existing M5 artifact belongs to a different implementation commit; archive it before rerun"
        )
    runners = {
        "e1": _run_e1,
        "e3": _run_e3,
        "e5": _run_e5,
        "e6": _run_e6,
        "w5": _run_w5,
        "e7": _run_e7,
        "e8": _run_e8,
    }
    groups = [item.strip().lower() for item in args.groups.split(",") if item.strip()]
    unknown = sorted(set(groups) - set(runners))
    if unknown:
        raise ValueError(f"unknown groups: {unknown}")
    for group in groups:
        print(f"starting M5 {group}", flush=True)
        payload["groups"][group] = runners[group](root, raw_root)
        payload["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"completed M5 {group}; checkpointed {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
