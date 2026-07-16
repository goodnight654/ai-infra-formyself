#!/usr/bin/env python3
"""Run G20 local-model load trials and explicit 7B-70B capacity blockers."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvforge.benchmark.provenance import (
    capture_experiment_provenance,
    repeated_statistics,
    sha256_file,
)
from kvforge.models.scale_strategy import (
    build_nominal_scale_matrix,
    discover_local_hf_snapshots,
)
from kvforge.rl.rollout_manager import _json_request
from kvforge.runtime.config import RuntimeConfig, load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http


CONFIGS = {
    ("qwen2.5-0.5b", "single"): Path("configs/serve/qwen_g20_05b_single.yaml"),
    ("qwen2.5-0.5b", "tp2"): Path("configs/serve/qwen_g20_05b_tp2.yaml"),
    ("qwen2.5-1.5b", "single"): Path("configs/serve/qwen_g20_15b_single.yaml"),
    ("qwen2.5-1.5b", "tp2"): Path("configs/serve/qwen_g20_15b_tp2.yaml"),
}


def _save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _clean_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    package_root = str(ROOT)
    environment["PYTHONPATH"] = (
        f"{package_root}:{environment['PYTHONPATH']}"
        if environment.get("PYTHONPATH")
        else package_root
    )
    for key in ("NO_PROXY", "no_proxy"):
        hosts = [item for item in environment.get(key, "").split(",") if item]
        for host in ("127.0.0.1", "localhost"):
            if host not in hosts:
                hosts.append(host)
        environment[key] = ",".join(hosts)
    return environment


def _assert_port_free(host: str, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"formal G20 port is already in use: {host}:{port}") from exc


def _wait_for_port_release(host: str, port: int, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            _assert_port_free(host, port)
            return
        except RuntimeError:
            time.sleep(0.1)
    raise TimeoutError(f"G20 port did not release within {timeout_s}s: {host}:{port}")


def _nvml_snapshot() -> list[dict[str, Any]]:
    import pynvml

    pynvml.nvmlInit()
    output = []
    try:
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode()
            if isinstance(name, bytes):
                name = name.decode()
            processes = []
            for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                used = getattr(process, "usedGpuMemory", None)
                processes.append(
                    {
                        "pid": int(process.pid),
                        "used_gpu_memory_bytes": int(used) if used is not None else None,
                    }
                )
            try:
                capability = list(pynvml.nvmlDeviceGetCudaComputeCapability(handle))
            except pynvml.NVMLError:
                capability = None
            output.append(
                {
                    "index": index,
                    "name": str(name),
                    "uuid": str(uuid),
                    "compute_capability": capability,
                    "memory_total_bytes": int(memory.total),
                    "memory_used_bytes": int(memory.used),
                    "memory_free_bytes": int(memory.free),
                    "compute_processes": processes,
                }
            )
    finally:
        pynvml.nvmlShutdown()
    return output


def _wait_gpu_idle(timeout_s: float = 30.0) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout_s
    last = _nvml_snapshot()
    while time.monotonic() < deadline:
        if all(not gpu["compute_processes"] for gpu in last):
            return last
        time.sleep(0.25)
        last = _nvml_snapshot()
    raise TimeoutError(f"GPU compute processes did not exit within {timeout_s}s: {last}")


def _probe(config: RuntimeConfig) -> dict[str, Any]:
    body, elapsed = _json_request(
        "POST",
        f"http://{config.serve.host}:{config.serve.port}/v1/completions",
        {
            "model": config.model.served_name,
            "prompt": "Complete in one short phrase: model capacity planning requires",
            "max_tokens": 8,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 20260716,
            "return_token_ids": True,
        },
        300,
    )
    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"unexpected G20 completion response: {body!r}")
    choice = choices[0]
    token_ids = choice.get("token_ids")
    if not isinstance(token_ids, list) or not token_ids:
        raise RuntimeError("G20 completion did not expose non-empty token ids")
    return {
        "text": str(choice["text"]),
        "token_ids": [int(token_id) for token_id in token_ids],
        "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage"),
        "elapsed_s": elapsed,
    }


def _gpu_by_index(snapshot: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row["index"]): row for row in snapshot}


def _validate_runtime_record(
    *,
    config: RuntimeConfig,
    baseline: list[dict[str, Any]],
    ready: list[dict[str, Any]],
    after: list[dict[str, Any]],
    probe: dict[str, Any],
    implementation_commit: str,
    record_commit: str,
) -> list[str]:
    failures: list[str] = []
    if record_commit != implementation_commit:
        failures.append("runtime record commit differs from implementation commit")
    if len(baseline) != 2 or len(ready) != 2 or len(after) != 2:
        failures.append("NVML did not expose exactly two GPUs")
        return failures
    if any(gpu["compute_processes"] for gpu in baseline):
        failures.append("baseline contained a foreign compute process")
    if any(gpu["compute_processes"] for gpu in after):
        failures.append("server compute process remained after shutdown")
    baseline_by_gpu = _gpu_by_index(baseline)
    ready_by_gpu = _gpu_by_index(ready)
    selected = set(config.serve.cuda_devices[: config.serve.tensor_parallel_size])
    for index in (0, 1):
        increase = (
            int(ready_by_gpu[index]["memory_used_bytes"])
            - int(baseline_by_gpu[index]["memory_used_bytes"])
        )
        processes = ready_by_gpu[index]["compute_processes"]
        if index in selected:
            if not processes:
                failures.append(f"selected GPU {index} has no vLLM compute process")
            if increase <= 512 * 1024**2:
                failures.append(f"selected GPU {index} allocation increase is too small")
        elif processes:
            failures.append(f"unselected GPU {index} unexpectedly has a compute process")
    if not probe["token_ids"] or not probe["text"]:
        failures.append("completion probe is empty")
    return failures


def run_cell(
    *,
    model_key: str,
    mode: str,
    repetition: int,
    config_path: Path,
    implementation_commit: str,
    raw_root: Path,
) -> dict[str, Any]:
    config = load_runtime_config(ROOT / config_path)
    cell_root = raw_root / model_key / mode / f"repeat-{repetition}"
    cell_root.mkdir(parents=True, exist_ok=True)
    _assert_port_free(config.serve.host, config.serve.port)
    baseline = _wait_gpu_idle()
    supervisor = ManagedProcess(
        name=f"g20-{model_key}-{mode}-r{repetition}",
        command=[
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "serve",
            "--config",
            str(ROOT / config_path),
        ],
        environment=_clean_environment(),
        log_path=cell_root / "supervisor.log",
    )
    failure: dict[str, Any] | None = None
    ready: list[dict[str, Any]] = []
    after: list[dict[str, Any]] = []
    probe: dict[str, Any] = {}
    startup_s: float | None = None
    try:
        started = time.perf_counter()
        supervisor.start()
        wait_for_http(
            f"http://{config.serve.host}:{config.serve.port}/health",
            [supervisor],
            timeout_sec=300,
        )
        time.sleep(0.5)
        if supervisor.poll() is not None:
            raise RuntimeError("G20 supervisor exited during readiness stabilization")
        startup_s = time.perf_counter() - started
        ready = _nvml_snapshot()
        probe = _probe(config)
    except Exception as exc:
        failure = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        supervisor.terminate(grace_sec=30)
        _wait_for_port_release(config.serve.host, config.serve.port)
        try:
            after = _wait_gpu_idle()
        except Exception as exc:
            if failure is None:
                failure = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            after = _nvml_snapshot()
        for engine_log in config.serve.log_dir.glob(f"{config.name}-*.log"):
            shutil.copy2(engine_log, cell_root / engine_log.name)

    runtime_payload = {
        "model_key": model_key,
        "mode": mode,
        "repetition": repetition,
        "implementation_commit": implementation_commit,
        "config_path": str(config_path),
        "config_sha256": sha256_file(ROOT / config_path),
        "model_path": str(config.model.path),
        "parallel_mode": config.serve.parallel_mode,
        "tensor_parallel_size": config.serve.tensor_parallel_size,
        "cuda_devices": list(config.serve.cuda_devices),
        "startup_s": startup_s,
        "probe": probe,
        "nvml": {"baseline": baseline, "ready": ready, "after_shutdown": after},
        "runtime_failure": failure,
    }
    failures: list[str] = []
    if failure is not None:
        failures.append(f"runtime failure: {failure['type']}: {failure['message']}")
    elif not ready or not after or not probe:
        failures.append("runtime record is incomplete")
    else:
        failures.extend(
            _validate_runtime_record(
                config=config,
                baseline=baseline,
                ready=ready,
                after=after,
                probe=probe,
                implementation_commit=implementation_commit,
                record_commit=runtime_payload["implementation_commit"],
            )
        )
    engine_logs = []
    for path in sorted(cell_root.glob(f"{config.name}-*.log")):
        engine_logs.append(
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    runtime_payload["engine_logs"] = engine_logs
    if not engine_logs:
        failures.append("vLLM engine log was not preserved")
    runtime_payload["validation_failures"] = failures
    runtime_payload["pass"] = not failures
    record_path = cell_root / "record.json"
    _save(record_path, runtime_payload)
    runtime_payload["record_path"] = str(record_path.relative_to(ROOT))
    runtime_payload["record_sha256"] = sha256_file(record_path)
    return runtime_payload


def _aggregate_runtime(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for model_key, mode in CONFIGS:
        rows = [
            record
            for record in records
            if record["model_key"] == model_key and record["mode"] == mode
        ]
        outputs = {
            (record.get("probe") or {}).get("text")
            for record in rows
            if record.get("probe")
        }
        token_sequences = {
            tuple((record.get("probe") or {}).get("token_ids", []))
            for record in rows
            if record.get("probe")
        }
        output.append(
            {
                "model_key": model_key,
                "mode": mode,
                "repeats": len(rows),
                "passes": sum(bool(record["pass"]) for record in rows),
                "startup_s": repeated_statistics(
                    float(record["startup_s"])
                    for record in rows
                    if record.get("startup_s") is not None
                ),
                "probe_latency_s": repeated_statistics(
                    float(record["probe"]["elapsed_s"])
                    for record in rows
                    if record.get("probe")
                ),
                "text_exact_across_repeats": len(outputs) == 1,
                "token_ids_exact_across_repeats": len(token_sequences) == 1,
            }
        )
    return output


def _local_model_rows(
    inventory: dict[str, Any],
    runtime_aggregate: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    targets = {
        "Qwen/Qwen2.5-0.5B-Instruct": "qwen2.5-0.5b",
        "Qwen/Qwen2.5-1.5B-Instruct": "qwen2.5-1.5b",
    }
    rows = []
    for repo_id, model_key in targets.items():
        matches = [
            record
            for record in inventory["records"]
            if record.get("repo_id") == repo_id
            and record.get("status") == "complete_local_checkpoint"
        ]
        if len(matches) != 1:
            rows.append(
                {
                    "model_key": model_key,
                    "repo_id": repo_id,
                    "status": "blocked_inventory_mismatch",
                    "matching_complete_snapshots": len(matches),
                }
            )
            continue
        checkpoint = matches[0]
        modes = {
            aggregate["mode"]: aggregate
            for aggregate in runtime_aggregate
            if aggregate["model_key"] == model_key
        }
        single = modes.get("single", {})
        tp2 = modes.get("tp2", {})
        rows.append(
            {
                "model_key": model_key,
                "repo_id": repo_id,
                "status": (
                    "runtime_single_and_tp2_verified"
                    if single.get("passes") == 3 and tp2.get("passes") == 3
                    else "runtime_verification_failed"
                ),
                "snapshot_path": checkpoint["snapshot_path"],
                "parameter_count": checkpoint["parameter_count"],
                "weight_bytes_on_disk": checkpoint["weight_bytes_on_disk"],
                "stored_dtypes": checkpoint["stored_dtypes"],
                "kv_bf16_bytes_per_token": checkpoint["kv_bf16_bytes_per_token"],
                "structure": checkpoint["structure"],
                "single": single,
                "tp2": tp2,
                "placement_strategy": (
                    "single or DP2 is capacity-sufficient; use measured workload objective to "
                    "choose DP2 vs single, and do not use TP2 merely because it loads"
                ),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    provenance = capture_experiment_provenance(
        ROOT,
        config_paths=tuple(CONFIGS.values()),
    )
    if provenance["git"]["dirty"]:
        raise RuntimeError(
            "formal G20 runs require a clean implementation commit; dirty paths="
            f"{provenance['git']['status_porcelain']}"
        )
    implementation_commit = provenance["git"]["commit"]
    cache_roots = (
        ROOT.parent / ".cache/huggingface/hub",
        Path.home() / ".cache/huggingface/hub",
    )
    inventory = discover_local_hf_snapshots(cache_roots)
    hardware = _wait_gpu_idle()
    if len(hardware) != 2:
        raise RuntimeError(f"formal G20 requires exactly two GPUs, found {len(hardware)}")
    totals = {int(gpu["memory_total_bytes"]) for gpu in hardware}
    if len(totals) != 1:
        raise RuntimeError(f"formal G20 requires equal per-GPU memory, found {totals}")
    per_gpu_total = totals.pop()
    nominal = build_nominal_scale_matrix(
        per_gpu_total_bytes=per_gpu_total,
        gpu_count=2,
        discovered_repo_ids=inventory["discovered_repo_ids"],
        cache_roots=cache_roots,
    )
    raw_root = ROOT / "benchmarks/raw/g20_model_scale" / implementation_commit[:12]
    raw_root.mkdir(parents=True, exist_ok=True)
    _save(raw_root / "run-provenance.json", provenance)
    _save(raw_root / "local-checkpoint-inventory.json", inventory)
    _save(raw_root / "nominal-capacity-floors.json", nominal)
    _save(raw_root / "live-hardware.json", hardware)

    records = []
    for (model_key, mode), config_path in CONFIGS.items():
        for repetition in range(1, args.repeats + 1):
            print(
                f"G20 {model_key} {mode} repeat {repetition}/{args.repeats}",
                flush=True,
            )
            record = run_cell(
                model_key=model_key,
                mode=mode,
                repetition=repetition,
                config_path=config_path,
                implementation_commit=implementation_commit,
                raw_root=raw_root,
            )
            records.append(record)
            print(
                f"  pass={record['pass']} failures={record['validation_failures']}",
                flush=True,
            )

    aggregate = _aggregate_runtime(records)
    local_models = _local_model_rows(inventory, aggregate)
    failures = [
        f"{record['model_key']} {record['mode']} r{record['repetition']}: {failure}"
        for record in records
        for failure in record["validation_failures"]
    ]
    if len(records) != 4 * args.repeats:
        failures.append("runtime matrix does not contain every local model/mode/repeat cell")
    if args.repeats < 3:
        failures.append("formal G20 requires at least three repeats")
    if any(row["status"] != "runtime_single_and_tp2_verified" for row in local_models):
        failures.append("one or more local causal LM checkpoints lack verified Single and TP2 loads")
    if any(row["runtime_status"] != "blocked_missing_checkpoint" for row in nominal):
        failures.append("an unrun nominal tier lacks an explicit environment blocker")
    proven_not_fit = [
        row
        for row in nominal
        if row["capacity_floors"]["bf16"]["single"][
            "physical_impossible_by_weight_floor"
        ]
    ]
    if not proven_not_fit:
        failures.append("no BF16 single-GPU non-fit boundary was proven")
    verified_single = [
        row
        for row in local_models
        if row.get("single", {}).get("passes") == args.repeats
    ]
    if not verified_single:
        failures.append("no real local checkpoint was verified to fit one GPU")
    largest_verified_single = max(
        verified_single,
        key=lambda row: int(row["parameter_count"]),
        default=None,
    )
    first_proven_not_fit = min(
        proven_not_fit,
        key=lambda row: int(row["nominal_parameter_count"]),
        default=None,
    )
    artifact = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": implementation_commit,
        "experiment": "G20 measured local models plus explicit 7B-70B scale boundaries",
        "provenance": provenance,
        "hardware": {
            "gpu_count": len(hardware),
            "per_gpu_total_bytes": per_gpu_total,
            "devices": hardware,
        },
        "methodology": {
            "repeats": args.repeats,
            "fresh_server_each_cell": True,
            "local_models": sorted({model_key for model_key, _ in CONFIGS}),
            "runtime_modes": ["single", "tp2"],
            "nominal_tiers": [row["tier_id"] for row in nominal],
            "network_access_used": False,
            "capacity_proof_rule": (
                "weight floor above physical memory proves non-fit; weight floor below "
                "memory never proves fit without a real checkpoint load"
            ),
        },
        "local_checkpoint_inventory": inventory,
        "local_runtime_records": records,
        "local_runtime_aggregate": aggregate,
        "local_model_strategy": local_models,
        "nominal_7b_70b_strategy": nominal,
        "boundaries": {
            "single_gpu_fit_measured": {
                "evidence_kind": "real_vllm_load_and_generate_three_fresh_repeats",
                "model": largest_verified_single,
            },
            "single_gpu_not_fit_proven": {
                "evidence_kind": "mathematical_bf16_weight_floor_above_generous_physical_total",
                "tier": first_proven_not_fit,
                "runtime_oom_claimed": False,
            },
            "unmeasured_7b_70b": {
                "status": "explicit_environment_blockers_recorded",
                "blocked_tier_count": len(nominal),
                "reason": "no complete local 7B-70B causal LM checkpoint",
            },
        },
        "validation_failures": failures,
        "pass": not failures,
    }
    artifact_path = ROOT / "artifacts/g20_model_scale_strategy.json"
    _save(artifact_path, artifact)
    print(
        f"G20 complete: pass={artifact['pass']} failures={len(failures)} "
        f"artifact={artifact_path}",
        flush=True,
    )
    return 0 if artifact["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
