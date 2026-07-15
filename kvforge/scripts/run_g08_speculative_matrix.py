#!/usr/bin/env python3
"""Run baseline versus draft-model speculative decoding at low/high concurrency."""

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

from kvforge.benchmark.runner import run_benchmark
from kvforge.benchmark.speculative_decoding import (
    compare_request_outputs,
    extract_speculative_engine_resolution,
    request_output_digest,
    summarize_g08_records,
)
from kvforge.benchmark.speculative_quality import run_speculative_quality_suite
from kvforge.observability.nvml_monitor import NvmlMonitor
from kvforge.runtime.config import RuntimeConfig, load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http


DEFAULT_CONFIGS = [
    Path("configs/serve/qwen_g08_baseline.yaml"),
    Path("configs/serve/qwen_g08_spec1.yaml"),
    Path("configs/serve/qwen_g08_spec3.yaml"),
    Path("configs/serve/qwen_g08_spec5.yaml"),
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
    return config.name.removeprefix("qwen-g08-")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_provenance(path: Path) -> dict[str, Any]:
    files = []
    for pattern in ("config.json", "tokenizer.json", "*.safetensors"):
        for candidate in sorted(path.glob(pattern)):
            if candidate.is_file() and candidate.name not in {
                str(item["name"]) for item in files
            }:
                files.append(
                    {
                        "name": candidate.name,
                        "size_bytes": candidate.stat().st_size,
                        "sha256": _sha256(candidate),
                    }
                )
    return {
        "path": str(path),
        "snapshot_revision": path.name,
        "files": files,
    }


def _runtime_provenance(config: RuntimeConfig) -> dict[str, Any]:
    runtime_python = config.serve.vllm_bin.parent / "python"
    code = """
import hashlib
import inspect
import json
from pathlib import Path
import vllm
from vllm.benchmarks import serve
from vllm.v1.spec_decode import metrics
paths = [Path(inspect.getsourcefile(module)).resolve() for module in (metrics, serve)]
print(json.dumps({
    "vllm_version": vllm.__version__,
    "sources": [
        {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in paths
    ],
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


def _load_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(summary["artifacts"]["requests_jsonl"])
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _normalize_copy(source: Path, destination: Path) -> Path:
    if not source.is_file():
        raise FileNotFoundError(f"vLLM engine log was not created: {source}")
    shutil.copyfile(source, destination)
    normalized = "\n".join(
        line.rstrip() for line in destination.read_text(encoding="utf-8").splitlines()
    )
    destination.write_text(normalized + "\n", encoding="utf-8")
    return destination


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


def _persist_variant(path: Path, record: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


async def _run_variant(
    config_path: Path,
    *,
    raw_root: Path,
    concurrencies: tuple[int, ...],
    repeats: int,
    low_requests: int,
    high_requests: int,
    server_timeout_sec: float,
    baseline_evidence: dict[tuple[int, int], dict[str, Any]],
    baseline_quality_answers: dict[str, str | None],
) -> dict[str, Any]:
    config = load_runtime_config(config_path)
    variant = _variant(config)
    variant_dir = raw_root / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    supervisor = ManagedProcess(
        name=f"g08-{variant}",
        command=[
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "serve",
            "--config",
            str(config_path),
        ],
        environment=environment,
        log_path=variant_dir / "supervisor.log",
    )
    lifecycle_monitor = NvmlMonitor(config.benchmark.monitor_interval_sec)
    stop_monitor = asyncio.Event()
    monitor_task = asyncio.create_task(lifecycle_monitor.run(stop_monitor))
    started = time.perf_counter()
    record: dict[str, Any] = {
        "variant": variant,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "status": "running",
        "runs": [],
    }
    record_path = variant_dir / "variant.json"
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
        for concurrency in concurrencies:
            requests = low_requests if concurrency == min(concurrencies) else high_requests
            for repeat_index in range(1, repeats + 1):
                print(
                    f"G08 {variant} concurrency={concurrency} "
                    f"repeat={repeat_index}/{repeats}",
                    flush=True,
                )
                benchmark = replace(
                    config.benchmark,
                    concurrency=concurrency,
                    requests=requests,
                )
                run_dir = variant_dir / f"concurrency-{concurrency}" / f"repeat-{repeat_index:02d}"
                summary = await run_benchmark(
                    config,
                    run_dir,
                    benchmark_override=benchmark,
                )
                rows = _load_rows(summary)
                requests_jsonl = str(Path(summary["artifacts"]["requests_jsonl"]))
                key = (concurrency, repeat_index)
                if variant == "baseline":
                    baseline_evidence[key] = {
                        "rows": rows,
                        "requests_jsonl": requests_jsonl,
                    }
                    reference_rows = rows
                else:
                    if key not in baseline_evidence:
                        raise RuntimeError(f"missing baseline output evidence for {key}")
                    reference_rows = baseline_evidence[key]["rows"]
                sequence_agreement = compare_request_outputs(
                    reference_rows,
                    rows,
                    expected_completion_tokens=benchmark.output_len,
                )
                sequence_agreement.update(
                    {
                        "reference_variant": "baseline",
                        "reference_output_digest": request_output_digest(reference_rows),
                        "candidate_output_digest": request_output_digest(rows),
                        "reference_requests_jsonl": (
                            requests_jsonl
                            if variant == "baseline"
                            else str(baseline_evidence[key]["requests_jsonl"])
                        ),
                        "candidate_requests_jsonl": requests_jsonl,
                    }
                )
                record["runs"].append(
                    {
                        "concurrency": concurrency,
                        "repeat": repeat_index,
                        "summary": summary,
                        "sequence_agreement": sequence_agreement,
                    }
                )
                _persist_variant(record_path, record)
        print(f"G08 {variant} closed-answer quality suite", flush=True)
        quality = await run_speculative_quality_suite(
            config,
            variant_dir / "quality-suite.json",
            concurrency=8,
            baseline_answers=(
                None if variant == "baseline" else baseline_quality_answers
            ),
        )
        record["quality_suite"] = quality
        if variant == "baseline":
            baseline_quality_answers.update(quality["answers"])
        record["status"] = "ok"
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        supervisor.terminate(grace_sec=30)
        await asyncio.sleep(2)
        stop_monitor.set()
        await monitor_task
        nvml_path = variant_dir / "lifecycle-nvml.jsonl"
        nvml_path.write_text(
            "".join(json.dumps(row) + "\n" for row in lifecycle_monitor.as_dicts()),
            encoding="utf-8",
        )
        try:
            record["lifecycle_nvml"] = _nvml_summary(
                lifecycle_monitor,
                int(config.serve.cuda_devices[0]),
            )
            record["lifecycle_nvml"]["artifact"] = str(nvml_path)
        except Exception as exc:
            record["lifecycle_nvml_error"] = f"{type(exc).__name__}: {exc}"
            record["status"] = "error"
        engine_source = config.serve.log_dir / f"{config.name}-{config.serve.parallel_mode}.log"
        engine_destination = variant_dir / "engine.log"
        try:
            _normalize_copy(engine_source, engine_destination)
            log_text = engine_destination.read_text(encoding="utf-8")
            record["engine_log"] = str(engine_destination)
            record["engine_log_sha256"] = _sha256(engine_destination)
            record["engine_resolution"] = extract_speculative_engine_resolution(log_text)
        except Exception as exc:
            record["engine_log_error"] = f"{type(exc).__name__}: {exc}"
            record["engine_resolution"] = extract_speculative_engine_resolution("")
            record["status"] = "error"
        _persist_variant(record_path, record)
    return record


def _write_result(
    output: Path,
    processed_output: Path,
    *,
    records: list[dict[str, Any]],
    repeats: int,
    concurrencies: tuple[int, ...],
    commit: str,
    provenance: dict[str, Any],
    model_provenance: dict[str, Any],
    low_requests: int,
    high_requests: int,
) -> dict[str, Any]:
    aggregate = summarize_g08_records(
        records,
        expected_repeats=repeats,
        expected_concurrencies=concurrencies,
    )
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": commit,
        "experiment": "G08 / E11 baseline versus draft-model speculative decoding",
        "runtime_provenance": provenance,
        "model_provenance": model_provenance,
        "methodology": {
            "target_model": "Qwen2.5-1.5B-Instruct",
            "draft_model": "Qwen2.5-0.5B-Instruct",
            "speculative_tokens": [1, 3, 5],
            "concurrencies": list(concurrencies),
            "repeats_per_cell": repeats,
            "requests_per_low_concurrency_repeat": low_requests,
            "requests_per_high_concurrency_repeat": high_requests,
            "warmup_requests_per_repeat": 4,
            "input_tokens": 128,
            "output_tokens": 128,
            "prefix_caching": False,
            "execution_mode": (
                "enforce_eager=True and VLLM_USE_V2_MODEL_RUNNER=0 for every variant"
            ),
            "deterministic_sampling": "temperature=0, min_tokens=max_tokens, ignore_eos=true",
            "acceptance_source": (
                "delta of vLLM Prometheus counters after warmup and around measured requests"
            ),
            "quality_gate": (
                "16 closed-answer bilingual arithmetic, logic, factual, and code tasks; "
                "accuracy and strict-format rate must be at least 75% and must not "
                "regress from baseline"
            ),
        },
        "semantic_boundaries": {
            "performance": (
                "speculative decoding is not required to improve every workload; throughput "
                "and latency regressions remain valid measured outcomes"
            ),
            "quality": (
                "closed-answer expected accuracy is the pass gate; full 128-token decoded "
                "sequence exact match is retained only as a divergence diagnostic because "
                "one different token changes the autoregressive suffix"
            ),
            "counter_scope": "warmup requests are excluded from every acceptance delta",
            "model_runner_scope": (
                "baseline and speculative variants are forced to V1 because installed "
                "vLLM falls back from V2 to V1 for draft_model"
            ),
        },
        "records": records,
        **aggregate,
    }
    expected_runs = 4 * len(concurrencies) * repeats
    actual_runs = sum(len(record.get("runs") or []) for record in records)
    result["expected_run_count"] = expected_runs
    result["actual_run_count"] = actual_runs
    result["matrix_complete"] = actual_runs == expected_runs
    result["pass"] = bool(result["pass"] and result["matrix_complete"])
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    processed_output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized, encoding="utf-8")
    processed_output.write_text(serialized, encoding="utf-8")
    return result


async def async_main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--low-requests", type=int, default=8)
    parser.add_argument("--high-requests", type=int, default=32)
    parser.add_argument("--server-timeout-sec", type=float, default=240.0)
    parser.add_argument("--raw-root", type=Path, default=Path("benchmarks/raw/g08"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/g08_speculative_decoding_matrix.json"),
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=Path("benchmarks/processed/g08_speculative_decoding_matrix.json"),
    )
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    concurrencies = tuple(sorted(set(args.concurrencies)))
    if len(concurrencies) != 2 or any(value <= 0 for value in concurrencies):
        parser.error("--concurrencies must contain exactly two positive values")

    configs = [load_runtime_config(path) for path in args.configs]
    variants = [_variant(config) for config in configs]
    required = ["baseline", "spec1", "spec3", "spec5"]
    if variants != required:
        parser.error(f"configs must be ordered as {required}; got {variants}")
    if args.output.exists() or args.processed_output.exists() or args.raw_root.exists():
        parser.error("formal G08 output already exists; choose fresh output/raw paths")

    commit = _git_commit()
    provenance = _runtime_provenance(configs[0])
    model_provenance = {
        "target": _snapshot_provenance(configs[0].model.path),
        "draft": _snapshot_provenance(configs[1].serve.spec_model),
    }
    baseline_evidence: dict[tuple[int, int], dict[str, Any]] = {}
    baseline_quality_answers: dict[str, str | None] = {}
    records: list[dict[str, Any]] = []
    for config_path in args.configs:
        record = await _run_variant(
            config_path,
            raw_root=args.raw_root,
            concurrencies=concurrencies,
            repeats=args.repeats,
            low_requests=args.low_requests,
            high_requests=args.high_requests,
            server_timeout_sec=args.server_timeout_sec,
            baseline_evidence=baseline_evidence,
            baseline_quality_answers=baseline_quality_answers,
        )
        records.append(record)

    result = _write_result(
        args.output,
        args.processed_output,
        records=records,
        repeats=args.repeats,
        concurrencies=concurrencies,
        commit=commit,
        provenance=provenance,
        model_provenance=model_provenance,
        low_requests=args.low_requests,
        high_requests=args.high_requests,
    )
    print(json.dumps(result["variants"], indent=2, ensure_ascii=False))
    if result["validation_failures"]:
        print(json.dumps(result["validation_failures"], indent=2, ensure_ascii=False))
    return 0 if result["pass"] else 2


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
