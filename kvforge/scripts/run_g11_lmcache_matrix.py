#!/usr/bin/env python3
"""Run G11/E10: GPU prefix cache versus LMCache CPU capacity extension."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvforge.benchmark.lmcache_offload import (
    parse_gpu_kv_capacity_tokens,
    parse_lmcache_transfers,
    request_rows_jsonl,
    run_eviction_workload,
    summarize_lmcache_transfers,
)
from kvforge.runtime.config import RuntimeConfig, load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http


DEFAULT_CONFIGS = (
    Path("configs/serve/qwen_g11_prefix_only.yaml"),
    Path("configs/serve/qwen_g11_lmcache_cpu.yaml"),
)


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _worktree_status() -> list[str]:
    output = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return output.splitlines()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _variant(config: RuntimeConfig) -> str:
    if config.serve.lmcache_config_file is not None:
        return "lmcache_cpu"
    return "prefix_only"


def _runtime_provenance(config: RuntimeConfig) -> dict[str, Any]:
    runtime_python = config.serve.vllm_bin.parent / "python"
    code = r"""
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import lmcache
import numpy
import torch
import vllm
from lmcache.integration.vllm import lmcache_connector_v1
from vllm.distributed.kv_transfer.kv_connector import factory
modules = [lmcache_connector_v1, factory]
print(json.dumps({
    "python": __import__("sys").version,
    "packages": {
        name: importlib.metadata.version(name)
        for name in ("lmcache", "vllm", "torch", "numpy", "aiohttp", "psutil")
    },
    "cuda": torch.version.cuda,
    "sources": [
        {
            "path": str(Path(inspect.getsourcefile(module)).resolve()),
            "sha256": hashlib.sha256(
                Path(inspect.getsourcefile(module)).resolve().read_bytes()
            ).hexdigest(),
        }
        for module in modules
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
    result = json.loads(completed.stdout)
    pip_check = subprocess.run(
        [str(runtime_python), "-m", "pip", "check"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    pip_freeze = subprocess.run(
        [str(runtime_python), "-m", "pip", "freeze", "--all"],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    result["pip_check"] = {
        "returncode": pip_check.returncode,
        "stdout": pip_check.stdout.strip(),
        "stderr": pip_check.stderr.strip(),
    }
    result["pip_freeze"] = pip_freeze
    return result


def _environment_lock(
    runtime: dict[str, Any],
    *,
    before_path: Path | None,
    after_path: Path | None,
) -> dict[str, Any]:
    before = (
        before_path.read_text(encoding="utf-8").splitlines()
        if before_path is not None and before_path.is_file()
        else []
    )
    after = (
        after_path.read_text(encoding="utf-8").splitlines()
        if after_path is not None and after_path.is_file()
        else list(runtime["pip_freeze"])
    )
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": runtime,
        "installation_snapshot": {
            "before_source": str(before_path) if before else None,
            "after_source": str(after_path) if after_path and after_path.is_file() else "live",
            "before_sha256": (
                hashlib.sha256(("\n".join(before) + "\n").encode()).hexdigest()
                if before
                else None
            ),
            "after_sha256": hashlib.sha256(
                ("\n".join(after) + "\n").encode()
            ).hexdigest(),
            "added": sorted(set(after) - set(before)) if before else [],
            "removed": sorted(set(before) - set(after)) if before else [],
            "before": before,
            "after": after,
        },
    }


def _model_provenance(path: Path) -> dict[str, Any]:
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


async def _monitor_process_tree(
    root_pid: int,
    stop: asyncio.Event,
    *,
    interval_sec: float,
) -> list[dict[str, Any]]:
    import psutil

    samples: list[dict[str, Any]] = []
    started = time.perf_counter()
    root = psutil.Process(root_pid)
    while not stop.is_set():
        sample = _sample_process_tree_rss(root)
        samples.append(
            {
                "monotonic_offset_s": time.perf_counter() - started,
                **sample,
            }
        )
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_sec)
        except TimeoutError:
            pass
    return samples


def _sample_process_tree_rss(root: Any) -> dict[str, Any]:
    """Sample a process and recursive descendants even when they change sessions."""

    import psutil

    rss = 0
    pids: list[int] = []
    try:
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        processes = []
    for process in processes:
        try:
            rss += int(process.memory_info().rss)
            pids.append(int(process.pid))
        except psutil.Error:
            continue
    return {
        "summed_process_rss_bytes": rss,
        "process_count": len(pids),
        "pids": sorted(pids),
    }


def _rss_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    nonzero = [row for row in samples if int(row["summed_process_rss_bytes"]) > 0]
    if not nonzero:
        return {
            "samples": len(samples),
            "baseline_rss_bytes": 0,
            "peak_rss_bytes": 0,
            "peak_increment_bytes": 0,
            "max_process_count": 0,
        }
    baseline = int(nonzero[0]["summed_process_rss_bytes"])
    peak = max(int(row["summed_process_rss_bytes"]) for row in nonzero)
    return {
        "samples": len(samples),
        "baseline_rss_bytes": baseline,
        "peak_rss_bytes": peak,
        "peak_increment_bytes": peak - baseline,
        "max_process_count": max(int(row["process_count"]) for row in nonzero),
        "semantics": (
            "sum of RSS across the supervisor's recursive process tree; child vLLM and "
            "EngineCore processes start new sessions, and shared pages may be double-counted"
        ),
    }


def _normalize_copy(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"engine log was not created: {source}")
    shutil.copyfile(source, destination)
    text = "\n".join(line.rstrip() for line in destination.read_text(encoding="utf-8").splitlines())
    destination.write_text(text + "\n", encoding="utf-8")


def _assess_run(record: dict[str, Any], *, min_revisit_fraction: float) -> list[str]:
    failures: list[str] = []
    variant = str(record["variant"])
    workload = record.get("workload") or {}
    methodology = workload.get("methodology") or {}
    revisit = workload.get("revisit") or {}
    metrics = (workload.get("metrics") or {}).get("revisit_delta") or {}
    target = int(methodology.get("prompt_len") or 0)
    working_set = int(methodology.get("working_set_tokens") or 0)
    capacity = int(record.get("gpu_kv_capacity_tokens") or 0)
    if record.get("status") != "ok":
        failures.append("run_status_not_ok")
    if capacity <= 0:
        failures.append("gpu_kv_capacity_missing")
    elif working_set <= capacity:
        failures.append("working_set_did_not_exceed_gpu_kv_capacity")
    if len(workload.get("requests") or []) != int(methodology.get("filler_count") or 0) + 2:
        failures.append("request_count_mismatch")
    if target <= 0:
        failures.append("target_prompt_length_missing")
        return failures
    threshold = int(target * min_revisit_fraction)
    cached = int(revisit.get("cached_prompt_tokens") or 0)
    external_hits = int(metrics.get("external_prefix_hits") or 0)
    transfers = record.get("lmcache_transfer_summary") or {}
    if variant == "prefix_only":
        if external_hits != 0:
            failures.append("baseline_has_external_cache_hits")
        if cached > int(target * 0.05):
            failures.append("baseline_target_was_not_evicted")
        if any((transfers.get(name) or {}).get("operations") for name in ("store", "retrieve")):
            failures.append("baseline_has_lmcache_transfers")
        if record.get("connector_active"):
            failures.append("baseline_connector_unexpected")
    else:
        if not record.get("connector_active"):
            failures.append("lmcache_connector_not_active")
        if not record.get("cpu_backend_active"):
            failures.append("lmcache_cpu_backend_not_active")
        if record.get("unstable_hash_warning"):
            failures.append("lmcache_hash_seed_warning_present")
        if cached < threshold:
            failures.append("lmcache_cached_prompt_below_threshold")
        if external_hits < threshold:
            failures.append("lmcache_external_hits_below_threshold")
        store = transfers.get("store") or {}
        retrieve = transfers.get("retrieve") or {}
        if int(store.get("transferred_tokens") or 0) < working_set:
            failures.append("lmcache_store_volume_below_working_set")
        if int(retrieve.get("transferred_tokens") or 0) < threshold:
            failures.append("lmcache_retrieve_volume_below_threshold")
        if float(store.get("effective_throughput_gbps") or 0) <= 0:
            failures.append("lmcache_store_bandwidth_missing")
        if float(retrieve.get("effective_throughput_gbps") or 0) <= 0:
            failures.append("lmcache_retrieve_bandwidth_missing")
        estimated_store_bytes = float(store.get("size_gb") or 0) * 1e9
        rss_growth = int((record.get("process_rss") or {}).get("peak_increment_bytes") or 0)
        if estimated_store_bytes > 0 and rss_growth < estimated_store_bytes * 0.40:
            failures.append("cpu_rss_growth_too_small_for_observed_store")
    return failures


async def _run_repeat(
    config_path: Path,
    *,
    repeat: int,
    raw_root: Path,
    prompt_len: int,
    filler_count: int,
    output_len: int,
    server_timeout_sec: float,
    min_revisit_fraction: float,
) -> dict[str, Any]:
    config = load_runtime_config(config_path)
    variant = _variant(config)
    run_dir = raw_root / variant / f"repeat-{repeat:02d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    supervisor = ManagedProcess(
        name=f"g11-{variant}-r{repeat}",
        command=[
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "serve",
            "--config",
            str(config_path),
        ],
        environment=environment,
        log_path=run_dir / "supervisor.log",
    )
    record: dict[str, Any] = {
        "variant": variant,
        "repeat": repeat,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "status": "running",
    }
    record_path = run_dir / "record.json"
    rss_stop = asyncio.Event()
    rss_task: asyncio.Task[list[dict[str, Any]]] | None = None
    started = time.perf_counter()
    try:
        supervisor.start()
        assert supervisor.pid is not None
        rss_task = asyncio.create_task(
            _monitor_process_tree(
                supervisor.pid,
                rss_stop,
                interval_sec=config.benchmark.monitor_interval_sec,
            )
        )
        await asyncio.to_thread(
            wait_for_http,
            f"http://{config.serve.host}:{config.serve.port}/health",
            [supervisor],
            server_timeout_sec,
        )
        record["startup_health_s"] = time.perf_counter() - started
        record["workload"] = await run_eviction_workload(
            config,
            prompt_len=prompt_len,
            filler_count=filler_count,
            output_len=output_len,
        )
        (run_dir / "requests.jsonl").write_text(
            request_rows_jsonl(record["workload"]),
            encoding="utf-8",
        )
        record["status"] = "ok"
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        supervisor.terminate(grace_sec=30)
        await asyncio.sleep(1.0)
        rss_stop.set()
        rss_samples = await rss_task if rss_task is not None else []
        rss_path = run_dir / "process-rss.jsonl"
        rss_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rss_samples),
            encoding="utf-8",
        )
        record["process_rss"] = _rss_summary(rss_samples)
        record["process_rss"]["artifact"] = str(rss_path)
        engine_source = config.serve.log_dir / f"{config.name}-{config.serve.parallel_mode}.log"
        engine_destination = run_dir / "engine.log"
        try:
            _normalize_copy(engine_source, engine_destination)
            log_text = engine_destination.read_text(encoding="utf-8")
            transfers = parse_lmcache_transfers(log_text)
            record["engine_log"] = str(engine_destination)
            record["engine_log_sha256"] = _sha256(engine_destination)
            record["gpu_kv_capacity_tokens"] = parse_gpu_kv_capacity_tokens(log_text)
            record["connector_active"] = "LMCacheConnectorV1Dynamic" in log_text
            record["cpu_backend_active"] = "Created backend: LocalCPUBackend" in log_text
            record["unstable_hash_warning"] = (
                "Using builtin hash without PYTHONHASHSEED set" in log_text
            )
            record["lmcache_transfers"] = [item.to_dict() for item in transfers]
            record["lmcache_transfer_summary"] = summarize_lmcache_transfers(transfers)
            engine_source.unlink(missing_ok=True)
        except Exception as exc:
            record["engine_log_error"] = f"{type(exc).__name__}: {exc}"
            record["status"] = "error"
        record["validation_failures"] = _assess_run(
            record,
            min_revisit_fraction=min_revisit_fraction,
        )
        record["pass"] = not record["validation_failures"]
        record_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return record


def _aggregate(records: list[dict[str, Any]], *, repeats: int) -> dict[str, Any]:
    failures: list[str] = []
    variants: dict[str, dict[str, Any]] = {}
    for variant in ("prefix_only", "lmcache_cpu"):
        rows = [record for record in records if record["variant"] == variant]
        if len(rows) != repeats:
            failures.append(f"{variant}: expected {repeats} repeats, got {len(rows)}")
        for record in rows:
            failures.extend(
                f"{variant}/repeat-{record['repeat']}: {failure}"
                for failure in record.get("validation_failures") or []
            )
        valid = [row for row in rows if row.get("workload")]
        ttft = [float(row["workload"]["revisit"]["ttft_ms"]) for row in valid]
        e2e = [float(row["workload"]["revisit"]["e2e_ms"]) for row in valid]
        variants[variant] = {
            "repeat_count": len(rows),
            "passing_repeats": sum(bool(row.get("pass")) for row in rows),
            "mean_revisit_ttft_ms": statistics.fmean(ttft) if ttft else None,
            "stdev_revisit_ttft_ms": statistics.stdev(ttft) if len(ttft) > 1 else 0.0,
            "mean_revisit_e2e_ms": statistics.fmean(e2e) if e2e else None,
            "stdev_revisit_e2e_ms": statistics.stdev(e2e) if len(e2e) > 1 else 0.0,
            "mean_cached_prompt_tokens": (
                statistics.fmean(
                    float(row["workload"]["revisit"]["cached_prompt_tokens"])
                    for row in valid
                )
                if valid
                else None
            ),
            "mean_process_rss_increment_bytes": (
                statistics.fmean(
                    float(row["process_rss"]["peak_increment_bytes"]) for row in rows
                )
                if rows
                else None
            ),
            "mean_store_throughput_gbps": (
                statistics.fmean(
                    float(
                        row["lmcache_transfer_summary"]["store"][
                            "effective_throughput_gbps"
                        ]
                    )
                    for row in rows
                )
                if rows
                else None
            ),
            "mean_retrieve_throughput_gbps": (
                statistics.fmean(
                    float(
                        row["lmcache_transfer_summary"]["retrieve"][
                            "effective_throughput_gbps"
                        ]
                    )
                    for row in rows
                )
                if rows
                else None
            ),
        }
    baseline = variants["prefix_only"]
    candidate = variants["lmcache_cpu"]
    if baseline["mean_revisit_ttft_ms"] and candidate["mean_revisit_ttft_ms"]:
        comparison = {
            "revisit_ttft_speedup": (
                baseline["mean_revisit_ttft_ms"] / candidate["mean_revisit_ttft_ms"]
            ),
            "revisit_ttft_change_percent": (
                (candidate["mean_revisit_ttft_ms"] / baseline["mean_revisit_ttft_ms"] - 1)
                * 100
            ),
            "revisit_e2e_speedup": (
                baseline["mean_revisit_e2e_ms"] / candidate["mean_revisit_e2e_ms"]
            ),
        }
    else:
        comparison = {}
    return {
        "variants": variants,
        "comparison": comparison,
        "validation_failures": failures,
        "pass": not failures,
    }


async def async_main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs=2, type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prompt-len", type=int, default=7168)
    parser.add_argument("--filler-count", type=int, default=20)
    parser.add_argument("--output-len", type=int, default=8)
    parser.add_argument("--min-revisit-fraction", type=float, default=0.90)
    parser.add_argument("--server-timeout-sec", type=float, default=240.0)
    parser.add_argument("--raw-root", type=Path, default=Path("benchmarks/raw/g11/formal"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/g11_lmcache_cpu_offload_matrix.json"),
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=Path("benchmarks/processed/g11_lmcache_cpu_offload_matrix.json"),
    )
    parser.add_argument(
        "--environment-output",
        type=Path,
        default=Path("artifacts/g11_environment_lock.json"),
    )
    parser.add_argument("--pip-before", type=Path, default=Path("/tmp/g11-pip-before.txt"))
    parser.add_argument("--pip-after", type=Path, default=Path("/tmp/g11-pip-after.txt"))
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    if min(args.prompt_len, args.filler_count, args.output_len) <= 0:
        parser.error("prompt/filler/output values must be positive")
    if not 0 < args.min_revisit_fraction <= 1:
        parser.error("--min-revisit-fraction must be in (0, 1]")
    if any(
        path.exists()
        for path in (
            args.raw_root,
            args.output,
            args.processed_output,
            args.environment_output,
        )
    ):
        parser.error("formal G11 outputs already exist; select fresh paths")

    configs = [load_runtime_config(path) for path in args.configs]
    variants = [_variant(config) for config in configs]
    if variants != ["prefix_only", "lmcache_cpu"]:
        parser.error(f"configs must resolve to prefix_only then lmcache_cpu; got {variants}")
    worktree_status = _worktree_status()
    if worktree_status:
        parser.error(
            "formal G11 run requires a clean implementation commit; dirty entries: "
            + ", ".join(worktree_status[:10])
        )

    commit = _git_commit()
    runtime = _runtime_provenance(configs[0])
    environment_lock = _environment_lock(
        runtime,
        before_path=args.pip_before,
        after_path=args.pip_after,
    )
    environment_lock["implementation_commit"] = commit
    args.environment_output.parent.mkdir(parents=True, exist_ok=True)
    args.environment_output.write_text(
        json.dumps(environment_lock, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    model = _model_provenance(configs[0].model.path)
    records: list[dict[str, Any]] = []
    for config_path, variant in zip(args.configs, variants):
        for repeat in range(1, args.repeats + 1):
            print(f"G11 {variant} repeat={repeat}/{args.repeats}", flush=True)
            records.append(
                await _run_repeat(
                    config_path,
                    repeat=repeat,
                    raw_root=args.raw_root,
                    prompt_len=args.prompt_len,
                    filler_count=args.filler_count,
                    output_len=args.output_len,
                    server_timeout_sec=args.server_timeout_sec,
                    min_revisit_fraction=args.min_revisit_fraction,
                )
            )
    aggregate = _aggregate(records, repeats=args.repeats)
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": commit,
        "experiment": "G11 / E10 prefix-only versus LMCache CPU KV offload",
        "runtime_provenance": {
            key: value for key, value in runtime.items() if key != "pip_freeze"
        },
        "environment_lock": str(args.environment_output),
        "model_provenance": model,
        "methodology": {
            "variants": variants,
            "repeats_per_variant": args.repeats,
            "prompt_len": args.prompt_len,
            "filler_count": args.filler_count,
            "unique_prefixes_before_revisit": args.filler_count + 1,
            "working_set_tokens": args.prompt_len * (args.filler_count + 1),
            "output_len": args.output_len,
            "request_concurrency": 1,
            "fresh_server_per_repeat": True,
            "deterministic_sampling": (
                "temperature=0, min_tokens=max_tokens, ignore_eos=true"
            ),
            "capacity_gate": "working set must exceed parsed native GPU KV token capacity",
            "revisit_gate": args.min_revisit_fraction,
        },
        "semantic_boundaries": {
            "baseline": "native vLLM prefix cache only; no external connector",
            "candidate": (
                "single-host in-process LMCache dynamic connector with LocalCPUBackend; "
                "this is not a multiprocess or disaggregated deployment claim"
            ),
            "rss": (
                "summed process-group RSS is lifecycle corroboration and may double-count "
                "shared pages; LMCache log transfer volume is the primary offload evidence"
            ),
            "performance": (
                "capacity correctness is the pass gate; TTFT/E2E improvement is measured "
                "but is not required and regressions remain valid outcomes"
            ),
        },
        "records": records,
        **aggregate,
    }
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.processed_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    args.processed_output.write_text(serialized, encoding="utf-8")
    print(json.dumps(aggregate, indent=2, ensure_ascii=False), flush=True)
    return 0 if result["pass"] else 2


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
