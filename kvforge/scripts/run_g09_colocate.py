#!/usr/bin/env python3
"""Run formal dual-GPU FSDP2 + dual-GPU TP2 vLLM phased-colocate trials.

The lifecycle probe deliberately uses sleep level 1.  Level 1 backs weights in
CPU memory and discards GPU allocations, so an unchanged policy can be restored
after the trainer phase.  Level 2 discards weights and is valid only when a
reload or weight-transfer phase repopulates them before inference.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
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
from kvforge.observability.colocate import (
    PhaseNvmlMonitor,
    combine_tp_worker_hashes,
    validate_phase_timeline,
)
from kvforge.rl.rollout_manager import _json_request
from kvforge.rl.weight_sync import VLLMControlClient
from kvforge.runtime.config import load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http
from kvforge.train.config import load_train_config


SERVE_CONFIG = Path("configs/serve/qwen_g09_tp2_colocate.yaml")
TRAIN_CONFIG = Path("configs/train/qwen_g09_fsdp2_colocate.yaml")
REQUIRED_PHASES = (
    "server_starting",
    "vllm_ready_before",
    "vllm_sleeping",
    "fsdp2_active",
    "fsdp2_complete",
    "vllm_waking",
    "vllm_ready_after",
    "complete",
)
MIB = 1024**2


def _save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _clean_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment["CUDA_VISIBLE_DEVICES"] = "0,1"
    environment["NCCL_P2P_DISABLE"] = "1"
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
    """Reject stale services before a health check can attach to the wrong PID."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise RuntimeError(
                f"G09 refuses to start because {host}:{port} is already in use"
            ) from exc


def _wait_for_port_release(host: str, port: int, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            _assert_port_free(host, port)
            return
        except RuntimeError:
            time.sleep(0.1)
    raise TimeoutError(f"G09 service port did not release within {timeout_s}s: {host}:{port}")


def _probe(base_url: str, model: str, seed: int) -> dict[str, Any]:
    body, elapsed = _json_request(
        "POST",
        f"{base_url}/v1/completions",
        {
            "model": model,
            "prompt": "Answer with one short sentence: why does deterministic inference matter?",
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": seed,
            "return_token_ids": True,
        },
        300,
    )
    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"unexpected deterministic probe response: {body!r}")
    choice = choices[0]
    token_ids = choice.get("token_ids")
    if not isinstance(token_ids, list) or not token_ids:
        raise RuntimeError(f"deterministic probe did not return token ids: {choice!r}")
    return {
        "text": str(choice["text"]),
        "token_ids": [int(token_id) for token_id in token_ids],
        "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage"),
        "elapsed_s": elapsed,
    }


def _training_result_path() -> Path:
    config = load_train_config(ROOT / TRAIN_CONFIG)
    invocation = f"{config.name}-start000000-end{config.max_steps:06d}"
    return config.result_dir / f"{invocation}.json"


def _copy_tree_with_hashes(source: Path, destination: Path) -> list[dict[str, Any]]:
    if not source.is_dir():
        return []
    shutil.copytree(source, destination, dirs_exist_ok=True)
    records = []
    for path in sorted(destination.rglob("*")):
        if path.is_file():
            records.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return records


def _phase_memory_evidence(
    statistics: dict[str, dict[str, dict[str, float | int]]]
) -> tuple[dict[str, Any], list[str]]:
    evidence: dict[str, Any] = {"by_gpu": {}}
    failures: list[str] = []
    for gpu in ("0", "1"):
        try:
            ready = statistics["vllm_ready_before"][gpu]
            sleeping = statistics["vllm_sleeping"][gpu]
            training = statistics["fsdp2_active"][gpu]
            ready_after = statistics["vllm_ready_after"][gpu]
        except KeyError:
            failures.append(f"GPU {gpu} lacks samples for a required phase")
            continue
        released = float(ready["memory_used_mean_bytes"]) - float(
            sleeping["memory_used_mean_bytes"]
        )
        training_increase = float(training["memory_used_max_bytes"]) - float(
            sleeping["memory_used_mean_bytes"]
        )
        evidence["by_gpu"][gpu] = {
            "vllm_ready_mean_bytes": ready["memory_used_mean_bytes"],
            "vllm_sleeping_mean_bytes": sleeping["memory_used_mean_bytes"],
            "vllm_sleep_released_bytes": released,
            "fsdp2_peak_observed_bytes": training["memory_used_max_bytes"],
            "fsdp2_increase_over_sleep_bytes": training_increase,
            "vllm_ready_after_mean_bytes": ready_after["memory_used_mean_bytes"],
        }
        if released <= 128 * MIB:
            failures.append(
                f"GPU {gpu} level-2 sleep released only {released / MIB:.1f} MiB"
            )
        if training_increase <= 128 * MIB:
            failures.append(
                f"GPU {gpu} did not show an FSDP2 allocation above sleeping baseline"
            )
    evidence["minimum_required_release_bytes"] = 128 * MIB
    evidence["minimum_required_training_increase_bytes"] = 128 * MIB
    return evidence, failures


def _validate_training(training: dict[str, Any], implementation_commit: str) -> list[str]:
    failures: list[str] = []
    if training.get("git_commit") != implementation_commit:
        failures.append("trainer result is not bound to the implementation commit")
    if training.get("mode") != "fsdp2" or training.get("world_size") != 2:
        failures.append("trainer was not a two-rank FSDP2 run")
    fsdp2 = training.get("fsdp2") or {}
    if not fsdp2.get("enabled") or fsdp2.get("world_size") != 2:
        failures.append("FSDP2 runtime report is not enabled at world size two")
    if fsdp2.get("api") != "torch.distributed.fsdp.fully_shard (FSDP2)":
        failures.append("trainer did not report the composable fully_shard API")
    if training.get("rank_trainable_parameter_hash_match") is not True:
        failures.append("FSDP2 rank trainable-parameter hashes do not match")
    ranks = training.get("rank_runtimes") or []
    if len(ranks) != 2 or {row.get("device") for row in ranks} != {"cuda:0", "cuda:1"}:
        failures.append("trainer does not contain both physical rank runtime records")
    for rank in ranks:
        profiler = rank.get("profiler") or {}
        nccl_names = [
            str(operator.get("key", ""))
            for operator in profiler.get("top_operators", [])
            if "nccl" in str(operator.get("key", "")).lower()
        ]
        if float(profiler.get("communication_self_device_time_us", 0)) <= 0 or not nccl_names:
            failures.append(f"rank {rank.get('rank')} lacks measured NCCL profiler evidence")
    steps = training.get("steps") or []
    if len(steps) != 2 or [step.get("step") for step in steps] != [1, 2]:
        failures.append("trainer step timeline does not contain exactly steps one and two")
    for step in steps:
        start = float(step.get("step_started_monotonic_s", -1))
        end = float(step.get("step_completed_monotonic_s", -1))
        if start < 0 or end <= start:
            failures.append(f"step {step.get('step')} has an invalid monotonic interval")
    if steps and any(
        float(right["step_started_monotonic_s"])
        < float(left["step_completed_monotonic_s"])
        for left, right in zip(steps, steps[1:])
    ):
        failures.append("trainer step intervals overlap or move backwards")
    return failures


def _step_timeline(training: dict[str, Any], monitor_anchor: float) -> list[dict[str, Any]]:
    return [
        {
            "step": int(step["step"]),
            "start_offset_s": float(step["step_started_monotonic_s"]) - monitor_anchor,
            "end_offset_s": float(step["step_completed_monotonic_s"]) - monitor_anchor,
            "step_time_s": float(step["step_time_s"]),
            "loss": float(step["loss"]),
            "forward_s": float(step["forward_s"]),
            "backward_s": float(step["backward_s"]),
            "optimizer_s": float(step["optimizer_s"]),
        }
        for step in training.get("steps", [])
    ]


def run_repeat(
    *,
    repetition: int,
    implementation_commit: str,
    raw_root: Path,
) -> dict[str, Any]:
    serve_config = load_runtime_config(ROOT / SERVE_CONFIG)
    train_config = load_train_config(ROOT / TRAIN_CONFIG)
    repeat_root = raw_root / f"repeat-{repetition}"
    repeat_root.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(train_config.output_dir / train_config.name, ignore_errors=True)
    shutil.rmtree(train_config.result_dir, ignore_errors=True)

    base_url = f"http://{serve_config.serve.host}:{serve_config.serve.port}"
    _assert_port_free(serve_config.serve.host, serve_config.serve.port)
    supervisor = ManagedProcess(
        name=f"g09-repeat-{repetition}",
        command=[
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "serve",
            "--config",
            str(ROOT / SERVE_CONFIG),
        ],
        environment=_clean_environment(),
        log_path=repeat_root / "vllm-supervisor.log",
    )
    monitor = PhaseNvmlMonitor((0, 1), interval_sec=0.1)
    failure: dict[str, Any] | None = None
    details: dict[str, Any] = {}
    try:
        monitor.start()
        monitor.mark("server_starting")
        supervisor.start()
        wait_for_http(f"{base_url}/health", [supervisor], timeout_sec=300)
        time.sleep(0.5)
        if supervisor.poll() is not None:
            raise RuntimeError(
                "G09 supervisor exited during readiness stabilization; refusing a stale health response"
            )
        monitor.mark("vllm_ready_before")

        client = VLLMControlClient(base_url, timeout=300)
        warmup = _probe(base_url, serve_config.model.served_name, seed=20260715)
        probe_before = _probe(base_url, serve_config.model.served_name, seed=20260716)
        raw_hash_before = client.receiver_hashes()
        hash_before = combine_tp_worker_hashes(raw_hash_before["results"])
        pause_s = client.pause(mode="wait")
        sleep_s = client.sleep(level=1, mode="wait")
        sleep_state = client.is_sleeping()
        monitor.mark("vllm_sleeping")
        time.sleep(0.8)
        if sleep_state["is_sleeping"] is not True:
            raise RuntimeError("vLLM did not enter sleep state")

        monitor.mark("fsdp2_active")
        trainer_log = repeat_root / "fsdp2-trainer.log"
        trainer_started_monotonic_s = time.perf_counter()
        with trainer_log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    "-m",
                    "kvforge.cli.main",
                    "train",
                    "--config",
                    str(ROOT / TRAIN_CONFIG),
                ],
                cwd=ROOT,
                env=_clean_environment(),
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=900,
            )
        trainer_completed_monotonic_s = time.perf_counter()
        monitor.mark("fsdp2_complete", returncode=completed.returncode)
        time.sleep(0.5)
        if completed.returncode:
            raise RuntimeError(
                f"FSDP2 trainer exited with {completed.returncode}; log={trainer_log}"
            )
        result_path = _training_result_path()
        if not result_path.is_file():
            raise FileNotFoundError(f"trainer result is missing: {result_path}")
        training = json.loads(result_path.read_text(encoding="utf-8"))
        copied_training_result = repeat_root / "fsdp2-result.json"
        _save(copied_training_result, training)
        output_files = _copy_tree_with_hashes(
            train_config.output_dir / train_config.name,
            repeat_root / "training-output",
        )

        monitor.mark("vllm_waking")
        wake_s = client.wake()
        resume_s = client.resume()
        wake_state = client.is_sleeping()
        wait_for_http(f"{base_url}/health", [supervisor], timeout_sec=120)
        time.sleep(0.5)
        monitor.mark("vllm_ready_after")
        probe_after = _probe(base_url, serve_config.model.served_name, seed=20260716)
        raw_hash_after = client.receiver_hashes()
        hash_after = combine_tp_worker_hashes(raw_hash_after["results"])
        time.sleep(0.5)
        monitor.mark("complete")

        details = {
            "warmup": warmup,
            "probe_before": probe_before,
            "probe_after": probe_after,
            "probe_text_exact": probe_before["text"] == probe_after["text"],
            "probe_token_ids_exact": probe_before["token_ids"] == probe_after["token_ids"],
            "raw_worker_hashes_before": raw_hash_before,
            "raw_worker_hashes_after": raw_hash_after,
            "tp_identity_before": hash_before,
            "tp_identity_after": hash_after,
            "tp_identity_exact": hash_before == hash_after,
            "control_latency_s": {
                "pause": pause_s,
                "sleep_level_1": sleep_s,
                "wake": wake_s,
                "resume": resume_s,
            },
            "sleep_state_after_sleep": sleep_state,
            "sleep_state_after_wake": wake_state,
            "trainer_subprocess": {
                "returncode": completed.returncode,
                "started_monotonic_s": trainer_started_monotonic_s,
                "completed_monotonic_s": trainer_completed_monotonic_s,
                "wall_s": trainer_completed_monotonic_s - trainer_started_monotonic_s,
                "command": [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    "-m",
                    "kvforge.cli.main",
                    "train",
                    "--config",
                    str(ROOT / TRAIN_CONFIG),
                ],
            },
            "training": training,
            "training_output_files": output_files,
            "step_timeline": _step_timeline(training, monitor.started_monotonic_s),
        }
    except Exception as exc:
        failure = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        try:
            if monitor._thread is not None:  # preserve samples on every failure path
                monitor.stop()
        except BaseException as exc:
            if failure is None:
                failure = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
        supervisor.terminate(grace_sec=30)
        _wait_for_port_release(serve_config.serve.host, serve_config.serve.port)
        for engine_log in serve_config.serve.log_dir.glob(f"{serve_config.name}-*.log"):
            shutil.copy2(engine_log, repeat_root / engine_log.name)

    samples_path = repeat_root / "nvml-samples.json"
    timeline_path = repeat_root / "phase-timeline.json"
    _save(samples_path, monitor.as_dicts())
    _save(timeline_path, monitor.timeline)
    phase_statistics = monitor.phase_statistics()
    _save(repeat_root / "phase-statistics.json", phase_statistics)

    failures = validate_phase_timeline(monitor.timeline, REQUIRED_PHASES)
    memory_evidence, memory_failures = _phase_memory_evidence(phase_statistics)
    failures.extend(memory_failures)
    if failure is not None:
        failures.append(f"runtime failure: {failure['type']}: {failure['message']}")
    training = details.get("training")
    if isinstance(training, dict):
        failures.extend(_validate_training(training, implementation_commit))
        step_timeline = details["step_timeline"]
        fsdp_phase = next(
            (
                event
                for event in monitor.timeline
                if event["phase"] == "fsdp2_active"
            ),
            None,
        )
        complete_phase = next(
            (
                event
                for event in monitor.timeline
                if event["phase"] == "fsdp2_complete"
            ),
            None,
        )
        if fsdp_phase and complete_phase and any(
            step["start_offset_s"] < fsdp_phase["monotonic_offset_s"]
            or step["end_offset_s"] > complete_phase["monotonic_offset_s"]
            for step in step_timeline
        ):
            failures.append("one or more trainer steps fall outside the FSDP2 phase")
    else:
        failures.append("no structured FSDP2 training result was produced")
    if details:
        if details.get("tp_identity_exact") is not True:
            failures.append("TP2 physical worker identity changed across sleep/train/wake")
        if details.get("probe_text_exact") is not True:
            failures.append("deterministic probe text changed across lifecycle")
        if details.get("probe_token_ids_exact") is not True:
            failures.append("deterministic probe token ids changed across lifecycle")
        if details["tp_identity_before"].get("worker_count") != 2:
            failures.append("vLLM did not return two physical TP worker hashes")
        if details["sleep_state_after_wake"].get("is_sleeping") is not False:
            failures.append("vLLM remained asleep after wake")

    record = {
        "repetition": repetition,
        "implementation_commit": implementation_commit,
        "raw_root": str(repeat_root.relative_to(ROOT)),
        "raw_artifacts": {
            "nvml_samples": {
                "path": str(samples_path.relative_to(ROOT)),
                "sha256": sha256_file(samples_path),
            },
            "phase_timeline": {
                "path": str(timeline_path.relative_to(ROOT)),
                "sha256": sha256_file(timeline_path),
            },
        },
        "timeline": monitor.timeline,
        "phase_statistics": phase_statistics,
        "memory_evidence": memory_evidence,
        **details,
        "runtime_failure": failure,
        "validation_failures": failures,
        "pass": not failures,
    }
    _save(repeat_root / "repeat-summary.json", record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    provenance = capture_experiment_provenance(
        ROOT,
        config_paths=(SERVE_CONFIG, TRAIN_CONFIG),
        data_paths=(Path("data/sft/math_train.jsonl"),),
    )
    if provenance["git"]["dirty"]:
        raise RuntimeError(
            "formal G09 runs require a clean implementation commit; dirty paths="
            f"{provenance['git']['status_porcelain']}"
        )
    implementation_commit = provenance["git"]["commit"]
    raw_root = ROOT / "benchmarks/raw/g09_colocate" / implementation_commit[:12]
    raw_root.mkdir(parents=True, exist_ok=True)
    _save(raw_root / "run-provenance.json", provenance)
    records = []
    for repetition in range(1, args.repeats + 1):
        print(f"G09 starting fresh repeat {repetition}/{args.repeats}", flush=True)
        record = run_repeat(
            repetition=repetition,
            implementation_commit=implementation_commit,
            raw_root=raw_root,
        )
        records.append(record)
        print(
            f"G09 repeat {repetition}: pass={record['pass']} "
            f"failures={record['validation_failures']}",
            flush=True,
        )

    aggregate_metrics = {
        "trainer_wall_s": repeated_statistics(
            record.get("trainer_subprocess", {}).get("wall_s", 0.0)
            for record in records
            if record.get("trainer_subprocess")
        ),
        "sleep_latency_s": repeated_statistics(
            record.get("control_latency_s", {}).get("sleep_level_1", 0.0)
            for record in records
            if record.get("control_latency_s")
        ),
        "wake_latency_s": repeated_statistics(
            record.get("control_latency_s", {}).get("wake", 0.0)
            for record in records
            if record.get("control_latency_s")
        ),
    }
    for gpu in ("0", "1"):
        aggregate_metrics[f"gpu_{gpu}_sleep_released_bytes"] = repeated_statistics(
            record.get("memory_evidence", {}).get("by_gpu", {}).get(gpu, {}).get(
                "vllm_sleep_released_bytes", 0.0
            )
            for record in records
            if gpu in record.get("memory_evidence", {}).get("by_gpu", {})
        )
        aggregate_metrics[f"gpu_{gpu}_fsdp2_peak_bytes"] = repeated_statistics(
            record.get("memory_evidence", {}).get("by_gpu", {}).get(gpu, {}).get(
                "fsdp2_peak_observed_bytes", 0.0
            )
            for record in records
            if gpu in record.get("memory_evidence", {}).get("by_gpu", {})
        )

    failures = [
        f"repeat {record['repetition']}: {failure}"
        for record in records
        for failure in record["validation_failures"]
    ]
    artifact = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": implementation_commit,
        "experiment": "G09 dual-GPU FSDP2 trainer plus dual-GPU TP2 vLLM phased colocate",
        "scope_boundary": {
            "what_this_proves": (
                "the same two physical GPUs can phase-share a real TP=2 vLLM and a "
                "real two-rank composable FSDP2 trainer through CPU-backed level-1 sleep"
            ),
            "what_this_does_not_claim": (
                "the FSDP2 phase is the project's audited SFT trainer; GRPO loss, "
                "policy updates, and weight-transfer correctness are independently "
                "covered by M4/G10-G13 and are not relabeled as this lifecycle test; "
                "level-2 sleep requires an explicit reload/transfer before inference"
            ),
        },
        "methodology": {
            "fresh_server_per_repeat": True,
            "repeats": args.repeats,
            "physical_gpus": [0, 1],
            "vllm_parallelism": {"tensor_parallel_size": 2, "data_parallel_size": 1},
            "trainer_parallelism": {"mode": "fsdp2", "world_size": 2},
            "sleep_level": 1,
            "sleep_semantics": "weights backed in CPU memory; GPU weight/KV allocations released",
            "nvml_interval_s": 0.1,
            "minimum_memory_delta_bytes": 128 * MIB,
            "deterministic_probe_seed": 20260716,
        },
        "provenance": provenance,
        "records": records,
        "aggregate_metrics": aggregate_metrics,
        "validation_failures": failures,
        "pass": len(records) == args.repeats and args.repeats >= 3 and not failures,
    }
    artifact_path = ROOT / "artifacts/g09_fsdp2_tp2_colocate.json"
    _save(artifact_path, artifact)
    print(
        f"G09 complete: pass={artifact['pass']} failures={len(failures)} "
        f"artifact={artifact_path}",
        flush=True,
    )
    return 0 if artifact["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
