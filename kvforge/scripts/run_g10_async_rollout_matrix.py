#!/usr/bin/env python3
"""Run the formal synchronous GRPO versus bounded async-rollout matrix."""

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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvforge.observability.nvml_monitor import NvmlMonitor
from kvforge.rl.async_metrics import summarize_g10_records
from kvforge.rl.config import RLConfig, load_rl_config
from kvforge.runtime.config import load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http


DEFAULT_RL_CONFIGS = [
    Path("configs/rl/qwen_g10_sync.yaml"),
    Path("configs/rl/qwen_g10_async.yaml"),
]


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_provenance(path: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for pattern in ("config.json", "tokenizer.json", "*.safetensors"):
        for candidate in sorted(path.glob(pattern)):
            if candidate.is_file() and candidate.name not in {item["name"] for item in files}:
                files.append(
                    {
                        "name": candidate.name,
                        "size_bytes": candidate.stat().st_size,
                        "sha256": _sha256(candidate),
                    }
                )
    return {"path": str(path), "snapshot_revision": path.name, "files": files}


def _runtime_provenance(runtime_python: Path) -> dict[str, Any]:
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    code = """
import json
import torch
import vllm
print(json.dumps({
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "nccl": torch.cuda.nccl.version(),
    "vllm": vllm.__version__,
    "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
}))
"""
    completed = subprocess.run(
        [str(runtime_python), "-c", code],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    sources = []
    for relative in (
        "kvforge/rl/async_rollout.py",
        "kvforge/rl/rollout_manager.py",
        "kvforge/rl/trainer.py",
    ):
        path = ROOT / relative
        sources.append({"path": relative, "sha256": _sha256(path)})
    return {**json.loads(completed.stdout), "implementation_sources": sources}


def _materialize_config(
    base: RLConfig,
    *,
    run_dir: Path,
    repeat: int,
    nccl_master_port: int,
) -> Path:
    values = base.to_dict()
    model = {
        "path": values.pop("model_path"),
        "tokenizer_path": values.pop("tokenizer_path"),
    }
    for key in ("name", "source_path"):
        values.pop(key, None)
    name = f"qwen-g10-{'sync' if base.rollout_schedule == 'synchronous' else 'async'}-r{repeat:02d}"
    values["reward_weights"] = dict(values["reward_weights"])
    values.update(
        {
            # Checkpoints are reproducible but large; keep them in the ignored
            # output tree while retaining their exact paths in the result.
            "output_dir": str(ROOT / "outputs" / "g10_formal" / name),
            "result_dir": str(run_dir / "results"),
            "replay_path": str(run_dir / "rollouts.jsonl"),
            "policy_state_path": str(run_dir / "policy_state.json"),
            "nccl_master_port": nccl_master_port,
        }
    )
    path = run_dir / "resolved-rl-config.yaml"
    path.write_text(
        yaml.safe_dump({"name": name, "model": model, "rl": values}, sort_keys=False),
        encoding="utf-8",
    )
    return path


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


def _persist(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


async def _run_one(
    *,
    base_config: RLConfig,
    server_config_path: Path,
    raw_root: Path,
    repeat: int,
    runtime_python: Path,
    server_timeout_sec: float,
) -> dict[str, Any]:
    server_config = load_runtime_config(server_config_path)
    mode = base_config.rollout_schedule
    mode_label = "sync" if mode == "synchronous" else "async"
    # Generated configs live inside run_dir. Make every configured artifact
    # path absolute so RLConfig does not resolve it relative to that file a
    # second time (which would silently create run_dir/benchmarks/raw/...).
    run_dir = (raw_root / mode_label / f"repeat-{repeat:02d}").absolute()
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved_config = _materialize_config(
        base_config,
        run_dir=run_dir,
        repeat=repeat,
        nccl_master_port=29730 + repeat + (0 if mode_label == "sync" else 20),
    )
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment["PYTHONPATH"] = str(ROOT)
    supervisor = ManagedProcess(
        name=f"g10-{mode_label}-r{repeat:02d}",
        command=[
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "serve",
            "--config",
            str(server_config_path),
        ],
        environment=environment,
        log_path=run_dir / "supervisor.log",
    )
    monitor = NvmlMonitor(server_config.benchmark.monitor_interval_sec)
    stop_monitor = asyncio.Event()
    monitor_task = asyncio.create_task(monitor.run(stop_monitor))
    record: dict[str, Any] = {
        "mode": mode,
        "repeat": repeat,
        "status": "running",
        "resolved_config": str(resolved_config),
    }
    record_path = run_dir / "record.json"
    started = time.perf_counter()
    try:
        await asyncio.sleep(0)
        supervisor.start()
        await asyncio.to_thread(
            wait_for_http,
            f"http://{server_config.serve.host}:{server_config.serve.port}/health",
            [supervisor],
            server_timeout_sec,
        )
        record["server_startup_s"] = time.perf_counter() - started
        trainer_log = run_dir / "trainer.log"
        command = [
            str(runtime_python),
            "-m",
            "kvforge.cli.main",
            "rl",
            "--config",
            str(resolved_config),
        ]
        record["trainer_command"] = command

        def run_trainer() -> subprocess.CompletedProcess[str]:
            with trainer_log.open("w", encoding="utf-8") as handle:
                return subprocess.run(
                    command,
                    cwd=ROOT,
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )

        train_started = time.perf_counter()
        completed = await asyncio.to_thread(run_trainer)
        record["trainer_process_wall_s"] = time.perf_counter() - train_started
        record["trainer_exit_code"] = completed.returncode
        record["trainer_log"] = str(trainer_log)
        record["trainer_log_sha256"] = _sha256(trainer_log)
        if completed.returncode != 0:
            raise RuntimeError(f"trainer exited with {completed.returncode}; log={trainer_log}")
        results = sorted((run_dir / "results").glob("*.json"))
        if len(results) != 1:
            raise RuntimeError(f"expected exactly one trainer result, got {results}")
        record["result_artifact"] = str(results[0])
        record["result"] = json.loads(results[0].read_text(encoding="utf-8"))
        record["status"] = "ok"
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        supervisor.terminate(grace_sec=30)
        await asyncio.sleep(1)
        stop_monitor.set()
        await monitor_task
        nvml_path = run_dir / "lifecycle-nvml.jsonl"
        nvml_path.write_text(
            "".join(json.dumps(row) + "\n" for row in monitor.as_dicts()),
            encoding="utf-8",
        )
        record["lifecycle_nvml_artifact"] = str(nvml_path)
        try:
            record["lifecycle_nvml"] = {
                str(index): _nvml_summary(monitor, index) for index in (0, 1)
            }
        except Exception as exc:
            record["status"] = "error"
            record["lifecycle_nvml_error"] = f"{type(exc).__name__}: {exc}"
        engine_source = (
            server_config.serve.log_dir
            / f"{server_config.name}-{server_config.serve.parallel_mode}.log"
        )
        try:
            engine_destination = run_dir / "engine.log"
            shutil.copyfile(engine_source, engine_destination)
            record["engine_log"] = str(engine_destination)
            record["engine_log_sha256"] = _sha256(engine_destination)
        except Exception as exc:
            record["status"] = "error"
            record["engine_log_error"] = f"{type(exc).__name__}: {exc}"
        record["lifecycle_wall_s"] = time.perf_counter() - started
        _persist(record_path, record)
    return record


async def async_main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-configs", nargs=2, type=Path, default=DEFAULT_RL_CONFIGS)
    parser.add_argument(
        "--server-config",
        type=Path,
        default=Path("configs/serve/qwen_g10_async_server.yaml"),
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--server-timeout-sec", type=float, default=240.0)
    parser.add_argument("--raw-root", type=Path, default=Path("benchmarks/raw/g10"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/g10_sync_async_matrix.json")
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=Path("benchmarks/processed/g10_sync_async_matrix.json"),
    )
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    if args.raw_root.exists() or args.output.exists() or args.processed_output.exists():
        parser.error("formal G10 outputs already exist; select fresh paths")

    configs = [load_rl_config(path) for path in args.rl_configs]
    if [config.rollout_schedule for config in configs] != [
        "synchronous",
        "asynchronous_prefetch",
    ]:
        parser.error("RL configs must be ordered synchronous, asynchronous_prefetch")
    if len({config.max_steps for config in configs}) != 1:
        parser.error("RL configs must use the same max_steps")
    server_config = load_runtime_config(args.server_config)
    runtime_python = server_config.serve.vllm_bin.parent / "python"
    commit = _git_commit()
    provenance = _runtime_provenance(runtime_python)
    model_provenance = _model_provenance(configs[0].model_path)

    records: list[dict[str, Any]] = []
    for config in configs:
        for repeat in range(1, args.repeats + 1):
            print(
                f"G10 {config.rollout_schedule} repeat={repeat}/{args.repeats}",
                flush=True,
            )
            records.append(
                await _run_one(
                    base_config=config,
                    server_config_path=args.server_config,
                    raw_root=args.raw_root,
                    repeat=repeat,
                    runtime_python=runtime_python,
                    server_timeout_sec=args.server_timeout_sec,
                )
            )

    validation = summarize_g10_records(
        records,
        repeats=args.repeats,
        steps=configs[0].max_steps,
    )
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": commit,
        "experiment": "G10 / E9 synchronous GRPO versus bounded asynchronous rollout",
        "runtime_provenance": provenance,
        "model_provenance": model_provenance,
        "methodology": {
            "model": "Qwen2.5-0.5B-Instruct",
            "placement": "trainer physical GPU 0, vLLM physical GPU 1",
            "optimizer_steps_per_repeat": configs[0].max_steps,
            "repeats_per_mode": args.repeats,
            "prompts_per_step": configs[0].prompts_per_step,
            "generations_per_prompt": configs[0].num_generations,
            "sync_policy_lag_limit": 0,
            "async_policy_lag_limit": 1,
            "async_protocol": (
                "prefetch exactly one next rollout under the current receiver policy; "
                "drain it before pause/weight-sync/cache-reset"
            ),
            "behavior_policy_evidence": (
                "generated token IDs and raw token log-probabilities returned by vLLM"
            ),
            "quality_gate": (
                "async exact-answer mean may not regress by more than 10 percentage points "
                "and mean reward may not regress by more than 0.25"
            ),
            "performance_gate": (
                "no speedup is assumed; positive or negative deltas are reported unchanged"
            ),
        },
        "semantic_boundaries": {
            "request_concurrency": (
                "concurrent prompt requests inside one rollout are not counted as async training"
            ),
            "overlap": (
                "only intersection of next-rollout generation time and current trainer work is counted"
            ),
            "weight_safety": (
                "no rollout may remain in flight while vLLM weights or prefix-cache state mutate"
            ),
        },
        "records": records,
        **validation,
    }
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.processed_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    args.processed_output.write_text(serialized, encoding="utf-8")
    print(json.dumps(result["comparison"], indent=2, ensure_ascii=False))
    if result["validation_failures"]:
        print(json.dumps(result["validation_failures"], indent=2, ensure_ascii=False))
    if result["quality_gate_failures"]:
        print(json.dumps(result["quality_gate_failures"], indent=2, ensure_ascii=False))
    return 0 if result["pass"] else 2


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
