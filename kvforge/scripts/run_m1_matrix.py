#!/usr/bin/env python3
"""Run M1 Single/TP2/DP2 serving experiments with automatic cleanup."""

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

import pyarrow as pa
import pyarrow.parquet as pq

from kvforge.benchmark.runner import run_benchmark, with_benchmark_overrides
from kvforge.runtime.config import load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http
from kvforge.runtime.placement import decide_placement


def _nvml_summary(path: Path) -> dict[str, object]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    by_gpu: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        by_gpu.setdefault(int(row["gpu_index"]), []).append(row)
    return {
        str(index): {
            "samples": len(samples),
            "peak_memory_bytes": max(int(row["memory_used_bytes"]) for row in samples),
            "mean_gpu_utilization_percent": sum(
                int(row["gpu_utilization_percent"]) for row in samples
            )
            / len(samples),
            "peak_power_watts": max(float(row["power_watts"]) for row in samples),
            "max_temperature_c": max(int(row["temperature_c"]) for row in samples),
        }
        for index, samples in by_gpu.items()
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
            Path("configs/serve/qwen_single.yaml"),
            Path("configs/serve/qwen_tp2.yaml"),
            Path("configs/serve/qwen_dp2.yaml"),
        ],
    )
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--requests-per-concurrency", type=int, default=0)
    parser.add_argument("--server-timeout-sec", type=float, default=180)
    parser.add_argument("--output-root", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_root = args.output_root / "raw" / "m1"
    processed_root = args.output_root / "processed"
    raw_root.mkdir(parents=True, exist_ok=True)
    processed_root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    git_commit = _git_commit(root)

    for config_path in args.configs:
        config = load_runtime_config(config_path)
        mode_dir = raw_root / config.name
        mode_dir.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.pop("LD_LIBRARY_PATH", None)
        command = [
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "serve",
            "--config",
            str(config_path),
        ]
        supervisor = ManagedProcess(
            name=f"m1-{config.name}",
            command=command,
            environment=environment,
            log_path=mode_dir / "supervisor.log",
        ).start()
        try:
            wait_for_http(
                f"http://{config.serve.host}:{config.serve.port}/health",
                [supervisor],
                timeout_sec=args.server_timeout_sec,
            )
            for concurrency in args.concurrency:
                requests = (
                    args.requests_per_concurrency
                    if args.requests_per_concurrency > 0
                    else max(16, concurrency * 2)
                )
                benchmark = with_benchmark_overrides(
                    config.benchmark,
                    input_len=args.input_len,
                    output_len=args.output_len,
                    concurrency=concurrency,
                    requests=requests,
                )
                summary = asyncio.run(
                    run_benchmark(config, mode_dir, benchmark_override=benchmark)
                )
                nvml_path = Path(summary["artifacts"]["nvml_jsonl"])
                summary["nvml_by_gpu"] = _nvml_summary(nvml_path)
                summary["placement"] = decide_placement(config).to_dict()
                summary["git_commit"] = git_commit
                summary_path = Path(summary["artifacts"]["summary_json"])
                summary_path.write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                summaries.append(summary)
                print(
                    f"{config.name} concurrency={concurrency}: "
                    f"output={summary['output_tokens_per_s']:.2f} tok/s "
                    f"p95_ttft={summary['p95_ttft_ms']:.2f} ms"
                )
        finally:
            supervisor.terminate(grace_sec=20)
            time.sleep(2)

    combined = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "experiment": "M1 Single vs TP2 vs independent-replica DP2",
        "input_len": args.input_len,
        "output_len": args.output_len,
        "summaries": summaries,
    }
    json_path = processed_root / "m1_placement_summary.json"
    json_path.write_text(
        json.dumps(combined, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    flat_rows = [
        {
            "run_id": summary["run_id"],
            "mode": summary["config"]["serve"]["parallel_mode"],
            "name": summary["config"]["name"],
            "input_len": summary["benchmark"]["input_len"],
            "output_len": summary["benchmark"]["output_len"],
            "concurrency": summary["benchmark"]["concurrency"],
            "requests": summary["benchmark"]["requests"],
            "successful_requests": summary["successful_requests"],
            "failed_requests": summary["failed_requests"],
            "requests_per_s": summary["requests_per_s"],
            "input_tokens_per_s": summary["input_tokens_per_s"],
            "output_tokens_per_s": summary["output_tokens_per_s"],
            "total_tokens_per_s": summary["total_tokens_per_s"],
            "goodput_requests_per_s": summary["goodput_requests_per_s"],
            "p50_ttft_ms": summary["p50_ttft_ms"],
            "p95_ttft_ms": summary["p95_ttft_ms"],
            "p99_ttft_ms": summary["p99_ttft_ms"],
            "p50_itl_ms": summary["p50_itl_ms"],
            "p95_itl_ms": summary["p95_itl_ms"],
            "p99_itl_ms": summary["p99_itl_ms"],
            "p50_e2e_ms": summary["p50_e2e_ms"],
            "p95_e2e_ms": summary["p95_e2e_ms"],
            "p99_e2e_ms": summary["p99_e2e_ms"],
        }
        for summary in summaries
    ]
    parquet_path = processed_root / "m1_placement_summary.parquet"
    pq.write_table(pa.Table.from_pylist(flat_rows), parquet_path)
    print(f"wrote {json_path} and {parquet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

