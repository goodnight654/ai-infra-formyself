#!/usr/bin/env python3
"""Run the formal M2 router, prefix-cache, and policy-isolation experiment."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp
import pyarrow as pa
import pyarrow.parquet as pq

from kvforge.benchmark.runner import run_benchmark
from kvforge.benchmark.workloads import shared_prefix_prompt
from kvforge.kv.budget import KVBudgetEstimator
from kvforge.runtime.config import RuntimeConfig, load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http


async def _json_request(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.request(method, url, json=payload) as response:
            text = await response.text()
            if response.status >= 400:
                raise RuntimeError(f"HTTP {response.status} from {url}: {text[:1000]}")
            return json.loads(text), dict(response.headers)


async def _completion(
    endpoint: str,
    model: str,
    prompt: list[int],
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 8,
        "min_tokens": 8,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
    }
    body, headers = await _json_request("POST", f"{endpoint}/v1/completions", payload)
    details = (body.get("usage") or {}).get("prompt_tokens_details") or {}
    return {
        "cached_tokens": int(details.get("cached_tokens") or 0),
        "prompt_tokens": int((body.get("usage") or {}).get("prompt_tokens") or 0),
        "replica_id": headers.get("X-KVForge-Replica", ""),
        "policy_version": headers.get("X-KVForge-Policy-Version", ""),
        "route_key": headers.get("X-KVForge-Route-Key", ""),
        "prefix_owner_hit": headers.get("X-KVForge-Prefix-Owner-Hit", "false") == "true",
    }


def _metric_totals(status: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(status.get("totals", {}).get(key, 0.0))
        for key in ("prefix_queries", "prefix_hits", "prefix_hit_rate", "evictions")
    }


def _metric_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    queries = after["prefix_queries"] - before["prefix_queries"]
    hits = after["prefix_hits"] - before["prefix_hits"]
    return {
        "prefix_queries": queries,
        "prefix_hits": hits,
        "prefix_hit_rate": hits / queries if queries else 0.0,
        "evictions": after["evictions"] - before["evictions"],
    }


def _routing_summary(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    by_replica: dict[str, int] = {}
    replicas_by_key: dict[str, set[str]] = {}
    owner_hits = 0
    for row in rows:
        replica = str(row["replica_id"])
        by_replica[replica] = by_replica.get(replica, 0) + 1
        replicas_by_key.setdefault(str(row["route_key"]), set()).add(replica)
        owner_hits += int(bool(row["prefix_owner_hit"]))
    return {
        "decisions": len(rows),
        "by_replica": by_replica,
        "route_keys": len(replicas_by_key),
        "route_keys_split_across_replicas": sum(
            len(replicas) > 1 for replicas in replicas_by_key.values()
        ),
        "prefix_owner_hits": owner_hits,
        "prefix_owner_hit_rate": owner_hits / len(rows) if rows else 0.0,
    }


def _budget_estimate(root: Path, config: RuntimeConfig) -> list[dict[str, Any]]:
    estimator = KVBudgetEstimator.from_model_manifest(root / "artifacts/model_manifest.json")
    estimates: list[dict[str, Any]] = []
    for index in range(config.serve.data_parallel_size):
        log_path = config.serve.log_dir / f"{config.name}-replica-{index}.log"
        text = log_path.read_text(encoding="utf-8")
        profiled_memory, _ = estimator.parse_vllm_profile(text)
        if profiled_memory is None:
            raise RuntimeError(f"vLLM profile was not found in {log_path}")
        estimate = estimator.estimate(
            available_memory_bytes=profiled_memory,
            input_tokens=config.benchmark.input_len,
            output_tokens=config.benchmark.output_len,
            safety_factor=0.90,
            profile_text=text,
        ).to_dict()
        estimate.update({"replica_id": f"replica-{index}", "source_log": str(log_path)})
        estimates.append(estimate)
    return estimates


async def _policy_isolation_check(config: RuntimeConfig) -> dict[str, Any]:
    endpoint = f"http://{config.serve.host}:{config.serve.port}"
    prompt = shared_prefix_prompt(
        input_len=config.benchmark.input_len,
        shared_prefix_len=config.benchmark.shared_prefix_len,
        prefix_token_id=config.benchmark.prompt_token_id,
        suffix_token_id=9000,
    )
    old_first = await _completion(endpoint, config.model.served_name, prompt)
    old_hot = await _completion(endpoint, config.model.served_name, prompt)
    status_before, _ = await _json_request("GET", f"{endpoint}/kvforge/status")
    old_state = status_before["policy"]
    update, _ = await _json_request(
        "POST",
        f"{endpoint}/kvforge/policy/update",
        {
            "weight_hash": "m2-synthetic-new-policy-hash",
            "last_sync_step": int(old_state["last_sync_step"]) + 1,
            "reset_cache": False,
        },
    )
    new_cold = await _completion(endpoint, config.model.served_name, prompt)
    new_hot = await _completion(endpoint, config.model.served_name, prompt)
    reset, _ = await _json_request("POST", f"{endpoint}/kvforge/cache/reset", {})
    after_reset = await _completion(endpoint, config.model.served_name, prompt)
    return {
        "old_policy": old_state,
        "new_policy": update["policy"],
        "old_first": old_first,
        "old_hot": old_hot,
        "new_cold_without_reset": new_cold,
        "new_hot_without_reset": new_hot,
        "explicit_reset": reset,
        "after_explicit_reset": after_reset,
        "salt_isolation_pass": (
            old_state["cache_salt"] != update["policy"]["cache_salt"]
            and old_hot["cached_tokens"] > 0
            and new_cold["cached_tokens"] == 0
            and new_hot["cached_tokens"] > 0
        ),
        "reset_pass": after_reset["cached_tokens"] == 0,
    }


def _git_commit(root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=[
            Path("configs/serve/qwen_dp2_m2_round_robin.yaml"),
            Path("configs/serve/qwen_dp2_m2_least_queue.yaml"),
            Path("configs/serve/qwen_dp2_m2_prefix_affinity.yaml"),
        ],
    )
    parser.add_argument("--server-timeout-sec", type=float, default=180)
    parser.add_argument("--keep-state", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_root = root / "benchmarks/raw/m2"
    processed_root = root / "benchmarks/processed"
    raw_root.mkdir(parents=True, exist_ok=True)
    processed_root.mkdir(parents=True, exist_ok=True)
    git_commit = _git_commit(root)
    results: list[dict[str, Any]] = []
    isolation: dict[str, Any] | None = None

    for raw_config_path in args.configs:
        config_path = raw_config_path if raw_config_path.is_absolute() else root / raw_config_path
        config = load_runtime_config(config_path)
        policy_dir = raw_root / config.serve.router_policy
        policy_dir.mkdir(parents=True, exist_ok=True)
        if not args.keep_state:
            for old_artifact in policy_dir.glob(f"{config.name}-*"):
                if old_artifact.is_file():
                    old_artifact.unlink()
            config.serve.policy_state_path.unlink(missing_ok=True)
            config.serve.route_log_path.unlink(missing_ok=True)
        environment = os.environ.copy()
        environment.pop("LD_LIBRARY_PATH", None)
        supervisor = ManagedProcess(
            name=f"m2-{config.name}",
            command=[
                sys.executable,
                "-m",
                "kvforge.cli.main",
                "serve",
                "--config",
                str(config_path),
            ],
            environment=environment,
            log_path=policy_dir / "supervisor.log",
        ).start()
        endpoint = f"http://{config.serve.host}:{config.serve.port}"
        try:
            wait_for_http(
                f"{endpoint}/health",
                [supervisor],
                timeout_sec=args.server_timeout_sec,
            )
            before_status, _ = asyncio.run(
                _json_request("GET", f"{endpoint}/kvforge/status")
            )
            benchmark = asyncio.run(run_benchmark(config, policy_dir))
            time.sleep(1)
            after_status, _ = asyncio.run(
                _json_request("GET", f"{endpoint}/kvforge/status")
            )
            result = {
                "router_policy": config.serve.router_policy,
                "config": config.to_dict(),
                "benchmark": benchmark,
                "backend_metrics_before": _metric_totals(before_status),
                "backend_metrics_after": _metric_totals(after_status),
                "backend_metric_delta": _metric_delta(
                    _metric_totals(before_status),
                    _metric_totals(after_status),
                ),
                "routing": _routing_summary(config.serve.route_log_path),
                "kv_budget": _budget_estimate(root, config),
            }
            if config.serve.router_policy == "prefix_affinity":
                isolation = asyncio.run(_policy_isolation_check(config))
                isolation_path = root / "artifacts/m2_policy_isolation.json"
                isolation_path.write_text(
                    json.dumps(isolation, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            results.append(result)
            print(
                f"{config.serve.router_policy}: "
                f"cache={result['backend_metric_delta']['prefix_hit_rate']:.3f} "
                f"p95_ttft={benchmark['p95_ttft_ms']:.2f} ms "
                f"output={benchmark['output_tokens_per_s']:.2f} tok/s"
            )
        finally:
            supervisor.terminate(grace_sec=20)
            time.sleep(2)

    combined = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "experiment": "M2 shared-prefix routing and policy-versioned KV cache",
        "results": results,
        "policy_isolation": isolation,
    }
    json_path = processed_root / "m2_kv_control_summary.json"
    json_path.write_text(
        json.dumps(combined, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = [
        {
            "router_policy": result["router_policy"],
            "requests": result["benchmark"]["request_count"],
            "failed_requests": result["benchmark"]["failed_requests"],
            "output_tokens_per_s": result["benchmark"]["output_tokens_per_s"],
            "p50_ttft_ms": result["benchmark"]["p50_ttft_ms"],
            "p95_ttft_ms": result["benchmark"]["p95_ttft_ms"],
            "p95_e2e_ms": result["benchmark"]["p95_e2e_ms"],
            "prefix_queries": result["backend_metric_delta"]["prefix_queries"],
            "prefix_hits": result["backend_metric_delta"]["prefix_hits"],
            "prefix_hit_rate": result["backend_metric_delta"]["prefix_hit_rate"],
            "evictions": result["backend_metric_delta"]["evictions"],
            "route_keys_split": result["routing"]["route_keys_split_across_replicas"],
            "prefix_owner_hit_rate": result["routing"]["prefix_owner_hit_rate"],
        }
        for result in results
    ]
    parquet_path = processed_root / "m2_kv_control_summary.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet_path)
    print(f"wrote {json_path} and {parquet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
