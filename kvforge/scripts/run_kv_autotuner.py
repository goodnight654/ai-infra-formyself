#!/usr/bin/env python3
"""Run a real vLLM KVAutoTuner search and preserve every candidate outcome."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kvforge.benchmark.runner import run_benchmark, with_benchmark_overrides
from kvforge.kv.autotuner import (
    KVAutoTuneConstraints,
    KVAutoTuner,
    apply_candidate,
    build_candidate_grid,
)
from kvforge.runtime.config import load_runtime_config
from kvforge.runtime.process_manager import wait_for_http
from kvforge.serve.vllm_engine import build_engine_spec


def _git_commit(root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/serve/qwen_single.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("benchmarks/raw/g02_autotuner"))
    parser.add_argument(
        "--records-jsonl",
        type=Path,
        default=Path("benchmarks/raw/g02_kv_autotuner_candidates.jsonl"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("artifacts/g02_kv_autotuner_summary.json"),
    )
    parser.add_argument("--port", type=int, default=8270)
    parser.add_argument("--input-len", type=int, default=512)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, nargs="+", default=[0.20, 0.25])
    parser.add_argument("--max-num-seqs", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--max-num-batched-tokens", type=int, nargs="+", default=[4096, 8192])
    parser.add_argument("--block-size", type=int, nargs="+", default=[16])
    parser.add_argument("--kv-cache-dtype", nargs="+", default=["auto"])
    parser.add_argument("--chunked-prefill", type=int, choices=(0, 1), nargs="+", default=[1])
    parser.add_argument("--prefix-caching", type=int, choices=(0, 1), nargs="+", default=[1])
    parser.add_argument("--startup-timeout-sec", type=float, default=180.0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    config_path = args.config if args.config.is_absolute() else root / args.config
    raw_dir = args.raw_dir if args.raw_dir.is_absolute() else root / args.raw_dir
    records_path = (
        args.records_jsonl if args.records_jsonl.is_absolute() else root / args.records_jsonl
    )
    summary_path = (
        args.summary_json if args.summary_json.is_absolute() else root / args.summary_json
    )
    raw_dir.mkdir(parents=True, exist_ok=True)
    base = load_runtime_config(config_path)
    benchmark = with_benchmark_overrides(
        base.benchmark,
        input_len=args.input_len,
        output_len=args.output_len,
        concurrency=args.concurrency,
        requests=args.requests,
    )
    candidates = build_candidate_grid(
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        block_size=args.block_size,
        kv_cache_dtype=args.kv_cache_dtype,
        chunked_prefill=[bool(value) for value in args.chunked_prefill],
        prefix_caching=[bool(value) for value in args.prefix_caching],
    )
    commit = _git_commit(root.parent)
    provenance = {
        "git_commit": commit,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "benchmark": {
            "input_len": args.input_len,
            "output_len": args.output_len,
            "concurrency": args.concurrency,
            "requests": args.requests,
        },
    }

    def evaluate(candidate) -> dict[str, Any]:
        tuned = apply_candidate(base, candidate)
        serve = replace(
            tuned.serve,
            port=args.port,
            log_dir=raw_dir / "servers",
        )
        tuned = replace(tuned, serve=serve)
        spec = build_engine_spec(tuned)
        process = spec.managed_process().start()
        started = time.perf_counter()
        try:
            wait_for_http(
                f"http://{serve.host}:{serve.port}/health",
                [process],
                timeout_sec=args.startup_timeout_sec,
            )
            startup_s = time.perf_counter() - started
            summary = asyncio.run(
                run_benchmark(
                    tuned,
                    raw_dir / candidate.candidate_id,
                    benchmark_override=benchmark,
                )
            )
            return {
                "status": "ok" if not summary["failed_requests"] else "error",
                "failed_requests": summary["failed_requests"],
                "oom_count": 0,
                "p95_ttft_ms": summary["p95_ttft_ms"],
                "p95_itl_ms": summary["p95_itl_ms"],
                "p95_e2e_ms": summary["p95_e2e_ms"],
                "goodput_requests_per_s": summary["goodput_requests_per_s"],
                "total_tokens_per_s": summary["total_tokens_per_s"],
                "source_artifact": summary["artifacts"]["summary_json"],
                "engine_log": str(spec.log_path),
                "startup_s": startup_s,
                "error": "; ".join(summary["errors"]),
            }
        finally:
            process.terminate(grace_sec=25)
            time.sleep(1)

    tuner = KVAutoTuner(
        KVAutoTuneConstraints(
            p95_ttft_ms=benchmark.slo_ttft_ms,
            p95_itl_ms=benchmark.slo_itl_ms,
            p95_e2e_ms=benchmark.slo_e2e_ms,
        ),
        provenance=provenance,
    )
    result = tuner.search(
        candidates,
        evaluate,
        records_jsonl=records_path,
        summary_json=summary_path,
    )
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.selected is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
