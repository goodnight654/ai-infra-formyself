#!/usr/bin/env python3
"""Run repeated vLLM eager/default/O0/O2/O3 cold-start and steady benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvforge.benchmark.optimization_levels import (
    extract_vllm_engine_resolution,
    summarize_g07_records,
)
from kvforge.benchmark.runner import run_benchmark
from kvforge.observability.nvml_monitor import NvmlMonitor
from kvforge.runtime.config import RuntimeConfig, load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http


DEFAULT_CONFIGS = [
    Path("configs/serve/qwen_g07_eager.yaml"),
    Path("configs/serve/qwen_g07_default_graph.yaml"),
    Path("configs/serve/qwen_g07_o0.yaml"),
    Path("configs/serve/qwen_g07_o2.yaml"),
    Path("configs/serve/qwen_g07_o3.yaml"),
]


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _variant(config: RuntimeConfig) -> str:
    return config.name.removeprefix("qwen-g07-").replace("-", "_")


def _runtime_provenance(config: RuntimeConfig) -> dict[str, Any]:
    runtime_python = config.serve.vllm_bin.parent / "python"
    code = """
import hashlib
import inspect
import json
from pathlib import Path
import vllm
from vllm.config.vllm import (
    OPTIMIZATION_LEVEL_TO_CONFIG,
    OptimizationLevel,
    VllmConfig,
)
source = Path(inspect.getsourcefile(OptimizationLevel)).resolve()
mapping = {}
for level in OptimizationLevel:
    config = OPTIMIZATION_LEVEL_TO_CONFIG[level]
    mapping[level.name] = {
        "value": int(level),
        "cudagraph_mode": str(config["compilation_config"]["cudagraph_mode"]),
    }
print(json.dumps({
    "vllm_version": vllm.__version__,
    "default_optimization_level": int(VllmConfig.optimization_level),
    "o2_o3_config_equal": (
        OPTIMIZATION_LEVEL_TO_CONFIG[OptimizationLevel.O2]
        == OPTIMIZATION_LEVEL_TO_CONFIG[OptimizationLevel.O3]
    ),
    "mapping": mapping,
    "source_path": str(source),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
}))
"""
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    completed = subprocess.run(
        [str(runtime_python), "-c", code],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def _nvml_summary(monitor: NvmlMonitor, gpu_index: int) -> dict[str, Any]:
    rows = [row for row in monitor.as_dicts() if int(row["gpu_index"]) == gpu_index]
    if not rows:
        raise RuntimeError(f"no lifecycle NVML samples for physical GPU {gpu_index}")
    baseline = int(rows[0]["memory_used_bytes"])
    peak = max(int(row["memory_used_bytes"]) for row in rows)
    return {
        "physical_gpu_index": gpu_index,
        "samples": len(rows),
        "baseline_memory_bytes": baseline,
        "peak_memory_bytes": peak,
        "peak_increment_from_baseline_bytes": peak - baseline,
        "mean_gpu_utilization_percent": sum(
            int(row["gpu_utilization_percent"]) for row in rows
        )
        / len(rows),
        "peak_gpu_utilization_percent": max(
            int(row["gpu_utilization_percent"]) for row in rows
        ),
        "peak_power_watts": max(float(row["power_watts"]) for row in rows),
    }


def _copy_engine_log(config: RuntimeConfig, destination: Path) -> Path:
    source = config.serve.log_dir / f"{config.name}-{config.serve.parallel_mode}.log"
    if not source.is_file():
        raise FileNotFoundError(f"vLLM engine log was not created: {source}")
    shutil.copyfile(source, destination)
    # Rich/tqdm progress updates use carriage returns. Formal text logs are
    # normalized before hashing so Git diffs and checks remain deterministic.
    normalized = "\n".join(
        line.rstrip() for line in destination.read_text(encoding="utf-8").splitlines()
    )
    destination.write_text(normalized + "\n", encoding="utf-8")
    return destination


async def _run_round(
    config_path: Path,
    round_index: int,
    raw_root: Path,
    server_timeout_sec: float,
) -> dict[str, Any]:
    config = load_runtime_config(config_path)
    variant = _variant(config)
    round_dir = raw_root / variant / f"round-{round_index:02d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    cache_root = (raw_root / "cache" / variant).absolute()
    cache_root.mkdir(parents=True, exist_ok=True)
    environment["VLLM_CACHE_ROOT"] = str(cache_root)
    supervisor = ManagedProcess(
        name=f"g07-{variant}-round-{round_index}",
        command=[
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "serve",
            "--config",
            str(config_path),
        ],
        environment=environment,
        log_path=round_dir / "supervisor.log",
    )
    lifecycle_monitor = NvmlMonitor(config.benchmark.monitor_interval_sec)
    stop_monitor = asyncio.Event()
    monitor_task = asyncio.create_task(lifecycle_monitor.run(stop_monitor))
    started = time.perf_counter()
    record: dict[str, Any] = {
        "variant": variant,
        "round": round_index,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "isolated_vllm_cache_root": str(cache_root),
        "status": "running",
    }
    engine_log_copy = round_dir / "engine.log"
    try:
        await asyncio.sleep(0)
        supervisor.start()
        await asyncio.to_thread(
            wait_for_http,
            f"http://{config.serve.host}:{config.serve.port}/health",
            [supervisor],
            server_timeout_sec,
        )
        record["startup_health_s"] = time.perf_counter() - started

        first_config = replace(
            config.benchmark,
            concurrency=1,
            requests=1,
            warmup_requests=0,
        )
        first = await run_benchmark(
            config,
            round_dir / "first_request",
            benchmark_override=first_config,
        )
        steady = await run_benchmark(
            config,
            round_dir / "steady",
            benchmark_override=config.benchmark,
        )
        record["first_request"] = first
        record["steady"] = steady
        record["status"] = "ok"
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        supervisor.terminate(grace_sec=30)
        await asyncio.sleep(2)
        stop_monitor.set()
        await monitor_task
        nvml_path = round_dir / "lifecycle-nvml.jsonl"
        nvml_path.write_text(
            "".join(json.dumps(row) + "\n" for row in lifecycle_monitor.as_dicts()),
            encoding="utf-8",
        )
        record["lifecycle_nvml"] = _nvml_summary(
            lifecycle_monitor,
            int(config.serve.cuda_devices[0]),
        )
        record["lifecycle_nvml"]["artifact"] = str(nvml_path)
        try:
            _copy_engine_log(config, engine_log_copy)
            log_text = engine_log_copy.read_text(encoding="utf-8")
            record["engine_log"] = str(engine_log_copy)
            record["engine_log_sha256"] = hashlib.sha256(
                engine_log_copy.read_bytes()
            ).hexdigest()
            record["engine_resolution"] = extract_vllm_engine_resolution(log_text)
        except Exception as exc:
            record["engine_log_error"] = f"{type(exc).__name__}: {exc}"
            record["engine_resolution"] = extract_vllm_engine_resolution("")
            record["status"] = "error"
        (round_dir / "round.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return record


def _write_result(
    output: Path,
    processed_output: Path,
    *,
    records: list[dict[str, Any]],
    rounds: int,
    commit: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    aggregate = summarize_g07_records(records)
    expected_records = rounds * 5
    complete = len(records) == expected_records and all(
        summary["rounds"] == rounds
        for summary in aggregate["variants"].values()
    )
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": commit,
        "experiment": "G07 vLLM eager/default CUDA Graph/O0/O2/O3",
        "runtime_provenance": provenance,
        "methodology": {
            "process_cold_start_rounds_per_variant": rounds,
            "compile_cache_protocol": (
                "each variant has an isolated VLLM_CACHE_ROOT; round 1 starts with an "
                "empty variant cache and rounds 2+ measure process cold starts with a warm "
                "compile cache"
            ),
            "first_request": {
                "warmup_requests": 0,
                "concurrency": 1,
                "requests": 1,
                "input_tokens": 128,
                "output_tokens": 64,
            },
            "steady": {
                "warmup_requests": 4,
                "concurrency": 8,
                "requests": 16,
                "input_tokens": 128,
                "output_tokens": 64,
            },
            "prefix_caching": False,
            "deterministic_sampling": "temperature=0 and ignore_eos=true",
            "startup_boundary": "supervisor spawn to HTTP health ready",
            "memory_boundary": "NVML samples from before spawn through shutdown",
            "engine_log_normalization": (
                "split carriage-return progress updates into newline-delimited text, "
                "strip trailing whitespace, then compute SHA-256"
            ),
        },
        "semantic_boundaries": {
            "default_graph": "optimization level omitted; vLLM runtime default applies",
            "enforce_eager": "vLLM disables torch.compile and CUDA Graphs",
            "o0": "vLLM source defines no compilation and no CUDA Graphs",
            "o2_o3": (
                "the installed vLLM runtime reports equal O2/O3 config dictionaries; "
                "both remain separately measured because RL_VLLM.md requires both"
            ),
            "startup_cache_scope": (
                "round 1 is first-use compilation; later rounds preserve only that variant's "
                "compile cache, so first-use and normal restart costs are reported separately"
            ),
        },
        "records": records,
        **aggregate,
    }
    result["matrix_complete"] = complete
    result["expected_record_count"] = expected_records
    result["pass"] = bool(aggregate["pass"] and complete)
    output.parent.mkdir(parents=True, exist_ok=True)
    processed_output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    output.write_text(serialized, encoding="utf-8")
    processed_output.write_text(serialized, encoding="utf-8")
    return result


async def async_main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--server-timeout-sec", type=float, default=240.0)
    parser.add_argument("--raw-root", type=Path, default=Path("benchmarks/raw/g07"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/g07_vllm_optimization_matrix.json"),
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=Path("benchmarks/processed/g07_vllm_optimization_matrix.json"),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("--rounds must be at least 2 for a repeated cold-start comparison")

    configs = [load_runtime_config(path) for path in args.configs]
    variants = {_variant(config) for config in configs}
    required = {"eager", "default_graph", "o0", "o2", "o3"}
    if variants != required:
        parser.error(
            f"configs must cover exactly {sorted(required)}; got {sorted(variants)}"
        )
    existing_variant_dirs = [
        args.raw_root / variant
        for variant in sorted(required)
        if (args.raw_root / variant).exists()
    ]
    if not args.resume and (
        args.output.exists()
        or args.processed_output.exists()
        or (args.raw_root / "cache").exists()
        or existing_variant_dirs
    ):
        parser.error(
            "formal G07 output already exists; use a fresh output/raw-root or --resume"
        )
    commit = _git_commit()
    provenance = _runtime_provenance(configs[0])
    records: list[dict[str, Any]] = []
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("implementation_commit") != commit:
            parser.error("--resume artifact commit differs from current HEAD")
        records = list(previous.get("records") or [])

    completed = {
        (str(record["variant"]), int(record["round"]))
        for record in records
        if record.get("status") == "ok"
    }
    for config_path in args.configs:
        config = load_runtime_config(config_path)
        variant = _variant(config)
        for round_index in range(1, args.rounds + 1):
            if (variant, round_index) in completed:
                continue
            print(f"G07 {variant} round {round_index}/{args.rounds}", flush=True)
            record = await _run_round(
                config_path,
                round_index,
                args.raw_root,
                args.server_timeout_sec,
            )
            records = [
                item
                for item in records
                if (str(item["variant"]), int(item["round"]))
                != (variant, round_index)
            ]
            records.append(record)
            result = _write_result(
                args.output,
                args.processed_output,
                records=records,
                rounds=args.rounds,
                commit=commit,
                provenance=provenance,
            )
            print(
                f"  status={record['status']} startup={record.get('startup_health_s')} "
                f"matrix_pass={result['pass']}",
                flush=True,
            )

    records.sort(key=lambda item: (str(item["variant"]), int(item["round"])))
    result = _write_result(
        args.output,
        args.processed_output,
        records=records,
        rounds=args.rounds,
        commit=commit,
        provenance=provenance,
    )
    print(json.dumps(result["variants"], indent=2, ensure_ascii=False))
    return 0 if result["pass"] else 2


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
