#!/usr/bin/env python3
"""Run formal G22 Policy Cache concurrency and crash fault injection."""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import shutil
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
from kvforge.kv.policy_transaction import (
    InFlightRequestRegistry,
    InFlightUpdateError,
)
from kvforge.kv.policy_version import (
    PolicyConflictError,
    PolicyVersionManager,
    WeightHashMismatchError,
)


CRASH_EXIT_CODE = 91
CRASH_PHASES = ("after_temp_fsync", "after_replace", "after_directory_fsync")


def _save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _reader_worker(
    state_path: str,
    output_path: str,
    ready: Any,
    stop: Any,
) -> None:
    manager = PolicyVersionManager(Path(state_path))
    ready.wait()
    with Path(output_path).open("w", encoding="utf-8") as handle:
        while not stop.is_set():
            state = manager.refresh()
            handle.write(
                json.dumps(
                    {
                        "monotonic_ns": time.monotonic_ns(),
                        "pid": os.getpid(),
                        "state": state.to_dict(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            handle.flush()
            time.sleep(0.0005)


def _contention_writer(
    state_path: str,
    result_path: str,
    writer_index: int,
    barrier: Any,
) -> None:
    manager = PolicyVersionManager(Path(state_path))
    weight_hash = f"contender-{writer_index:02d}"
    candidate = manager.preview(weight_hash=weight_hash, last_sync_step=1)
    barrier.wait()
    started = time.perf_counter()
    try:
        state = manager.commit(candidate, observed_weight_hash=weight_hash)
        result = {"status": "committed", "state": state.to_dict()}
    except PolicyConflictError as exc:
        result = {
            "status": "conflict",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "durable_state": manager.state.to_dict(),
        }
    result.update(
        {
            "writer_index": writer_index,
            "pid": os.getpid(),
            "elapsed_s": time.perf_counter() - started,
        }
    )
    _save(Path(result_path), result)


def _crash_writer(state_path: str, phase: str) -> None:
    def fault_injector(observed_phase: str, _state: Any, _temporary: Path) -> None:
        if observed_phase == phase:
            os._exit(CRASH_EXIT_CODE)

    manager = PolicyVersionManager(
        Path(state_path),
        fault_injector=fault_injector,
    )
    candidate = manager.preview(weight_hash=f"crash-{phase}", last_sync_step=1)
    manager.commit(candidate, observed_weight_hash=f"crash-{phase}")
    os._exit(0)


def _wait_process(process: Any, *, timeout_s: float = 15.0) -> int:
    process.join(timeout_s)
    if process.is_alive():
        process.terminate()
        process.join(5)
        raise TimeoutError(f"child process {process.pid} did not exit")
    if process.exitcode is None:
        raise RuntimeError(f"child process {process.pid} has no exit code")
    return int(process.exitcode)


def _wait_readers_observe(
    paths: list[Path],
    version: int,
    *,
    timeout_s: float = 3.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(
            path.is_file()
            and any(row["state"]["policy_version"] == version for row in _jsonl(path))
            for path in paths
        ):
            return
        time.sleep(0.005)
    raise TimeoutError(f"not every reader observed final version {version}")


def _run_reader_linearization(
    raw_dir: Path,
    context: Any,
    *,
    reader_count: int,
    writes: int,
) -> dict[str, Any]:
    case_dir = raw_dir / "reader-linearization"
    case_dir.mkdir(parents=True, exist_ok=True)
    state_path = case_dir / "policy.json"
    manager = PolicyVersionManager(state_path, initial_weight_hash="linear-v0")
    committed = [manager.state.to_dict()]
    stop = context.Event()
    ready = context.Barrier(reader_count + 1)
    reader_paths = [case_dir / f"reader-{index}.jsonl" for index in range(reader_count)]
    readers = [
        context.Process(
            target=_reader_worker,
            args=(str(state_path), str(reader_paths[index]), ready, stop),
        )
        for index in range(reader_count)
    ]
    for reader in readers:
        reader.start()
    ready.wait(timeout=10)
    started = time.perf_counter()
    try:
        for version in range(1, writes + 1):
            state = manager.update(
                weight_hash=f"linear-v{version}",
                last_sync_step=version,
            )
            committed.append(state.to_dict())
            time.sleep(0.00075)
        _wait_readers_observe(reader_paths, writes)
    finally:
        stop.set()
        for reader in readers:
            _wait_process(reader)
    elapsed_s = time.perf_counter() - started
    committed_by_version = {row["policy_version"]: row for row in committed}
    validation_failures: list[str] = []
    reader_summaries = []
    total_observations = 0
    for path in reader_paths:
        rows = _jsonl(path)
        versions = [int(row["state"]["policy_version"]) for row in rows]
        total_observations += len(rows)
        if not rows:
            validation_failures.append(f"{path.name} recorded no observations")
        if versions != sorted(versions):
            validation_failures.append(f"{path.name} observed a version regression")
        for row in rows:
            version = int(row["state"]["policy_version"])
            if row["state"] != committed_by_version.get(version):
                validation_failures.append(
                    f"{path.name} observed a state outside the committed linear history"
                )
                break
        if writes not in versions:
            validation_failures.append(f"{path.name} did not observe the final version")
        reader_summaries.append(
            {
                "path": str(path.relative_to(ROOT)),
                "pid": rows[0]["pid"] if rows else None,
                "observations": len(rows),
                "first_version": versions[0] if versions else None,
                "last_version": versions[-1] if versions else None,
                "unique_versions": len(set(versions)),
                "monotonic": versions == sorted(versions),
            }
        )
    _save(case_dir / "committed-states.json", committed)
    return {
        "pass": not validation_failures,
        "reader_processes": reader_count,
        "writer_processes": 1,
        "commits": writes,
        "total_observations": total_observations,
        "final_version": manager.refresh().policy_version,
        "elapsed_s": elapsed_s,
        "reader_summaries": reader_summaries,
        "validation_failures": validation_failures,
    }


def _run_writer_contention(
    raw_dir: Path,
    context: Any,
    *,
    contenders: int,
) -> dict[str, Any]:
    case_dir = raw_dir / "writer-contention"
    case_dir.mkdir(parents=True, exist_ok=True)
    state_path = case_dir / "policy.json"
    PolicyVersionManager(state_path, initial_weight_hash="contention-v0")
    barrier = context.Barrier(contenders + 1)
    result_paths = [case_dir / f"writer-{index}.json" for index in range(contenders)]
    processes = [
        context.Process(
            target=_contention_writer,
            args=(str(state_path), str(result_paths[index]), index, barrier),
        )
        for index in range(contenders)
    ]
    for process in processes:
        process.start()
    barrier.wait(timeout=10)
    exit_codes = [_wait_process(process) for process in processes]
    results = [json.loads(path.read_text(encoding="utf-8")) for path in result_paths]
    committed = [row for row in results if row["status"] == "committed"]
    conflicts = [row for row in results if row["status"] == "conflict"]
    durable = PolicyVersionManager(state_path).state
    failures = []
    if exit_codes != [0] * contenders:
        failures.append(f"writer exit codes were {exit_codes}")
    if len(committed) != 1:
        failures.append(f"expected one committed writer, got {len(committed)}")
    if len(conflicts) != contenders - 1:
        failures.append(f"expected {contenders - 1} conflicts, got {len(conflicts)}")
    if durable.policy_version != 1:
        failures.append(f"durable version is {durable.policy_version}, expected 1")
    return {
        "pass": not failures,
        "contenders": contenders,
        "committed": len(committed),
        "conflicts": len(conflicts),
        "winner": committed[0] if len(committed) == 1 else None,
        "durable_state": durable.to_dict(),
        "exit_codes": exit_codes,
        "validation_failures": failures,
    }


def _run_crash_recovery(raw_dir: Path, context: Any) -> dict[str, Any]:
    case_dir = raw_dir / "crash-recovery"
    case_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    failures = []
    for phase in CRASH_PHASES:
        phase_dir = case_dir / phase
        phase_dir.mkdir(parents=True, exist_ok=True)
        state_path = phase_dir / "policy.json"
        before = PolicyVersionManager(
            state_path,
            initial_weight_hash="crash-v0",
        ).state
        process = context.Process(target=_crash_writer, args=(str(state_path), phase))
        process.start()
        exit_code = _wait_process(process)
        primary_before_recovery = json.loads(state_path.read_text(encoding="utf-8"))
        orphans_before = sorted(
            str(path.relative_to(ROOT)) for path in phase_dir.glob(".policy.json.*.tmp")
        )
        recovered = PolicyVersionManager(state_path).recover()
        orphans_after = sorted(
            str(path.relative_to(ROOT)) for path in phase_dir.glob(".policy.json.*.tmp")
        )
        expected_version = 0 if phase == "after_temp_fsync" else 1
        case_failures = []
        if exit_code != CRASH_EXIT_CODE:
            case_failures.append(f"exit code {exit_code} != {CRASH_EXIT_CODE}")
        if recovered.policy_version != expected_version:
            case_failures.append(
                f"recovered version {recovered.policy_version} != {expected_version}"
            )
        if phase == "after_temp_fsync" and not orphans_before:
            case_failures.append("pre-replace crash did not leave the expected orphan temp")
        if orphans_after:
            case_failures.append("recovery did not remove orphan temporary files")
        case = {
            "phase": phase,
            "pass": not case_failures,
            "exit_code": exit_code,
            "before": before.to_dict(),
            "primary_before_recovery": primary_before_recovery,
            "expected_recovered_version": expected_version,
            "recovered": recovered.to_dict(),
            "orphan_temps_before_recovery": orphans_before,
            "orphan_temps_after_recovery": orphans_after,
            "validation_failures": case_failures,
        }
        _save(phase_dir / "case.json", case)
        cases.append(case)
        failures.extend(f"{phase}: {failure}" for failure in case_failures)
    return {
        "pass": not failures,
        "hard_exit_code": CRASH_EXIT_CODE,
        "cases": cases,
        "validation_failures": failures,
    }


def _run_hash_mismatch(raw_dir: Path) -> dict[str, Any]:
    case_dir = raw_dir / "hash-mismatch"
    case_dir.mkdir(parents=True, exist_ok=True)
    state_path = case_dir / "policy.json"
    manager = PolicyVersionManager(state_path, initial_weight_hash="hash-v0")
    before = manager.state
    before_sha256 = sha256_file(state_path)
    candidate = manager.preview(weight_hash="expected-receiver-hash", last_sync_step=1)
    error = None
    try:
        manager.commit(candidate, observed_weight_hash="corrupted-receiver-hash")
    except WeightHashMismatchError as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    after = manager.refresh()
    after_sha256 = sha256_file(state_path)
    passed = (
        error is not None
        and before == after
        and before_sha256 == after_sha256
        and after.policy_version == 0
    )
    result = {
        "pass": passed,
        "candidate": candidate.to_dict(),
        "observed_weight_hash": "corrupted-receiver-hash",
        "error": error,
        "before": before.to_dict(),
        "after": after.to_dict(),
        "state_file_sha256_before": before_sha256,
        "state_file_sha256_after": after_sha256,
        "logical_version_unchanged": before.policy_version == after.policy_version,
        "state_bytes_unchanged": before_sha256 == after_sha256,
        "validation_failures": [] if passed else ["hash mismatch became visible or was not rejected"],
    }
    _save(case_dir / "case.json", result)
    return result


async def _inflight_scenario(state_path: Path, requests: int) -> dict[str, Any]:
    manager = PolicyVersionManager(state_path, initial_weight_hash="inflight-v0")
    registry = InFlightRequestRegistry()
    cancelled: list[int] = []
    observations: list[dict[str, Any]] = []

    async def wait_for_active(expected: int) -> None:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if registry.active_count == expected:
                return
            await asyncio.sleep(0)
        raise TimeoutError(f"in-flight count did not reach {expected}")

    reject_release = asyncio.Event()

    async def reject_probe() -> None:
        registry.register_current()
        try:
            await reject_release.wait()
        finally:
            registry.complete_current()

    reject_task = asyncio.create_task(reject_probe())
    await wait_for_active(1)
    reject_error = None
    try:
        await registry.quiesce("reject", timeout_s=1.0)
    except InFlightUpdateError as exc:
        reject_error = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        registry.resume()
    reject_preserved_request = not reject_task.done()
    reject_release.set()
    await reject_task

    old_state = manager.state

    async def request(index: int) -> None:
        registry.register_current()
        observations.append(
            {
                "request": index,
                "policy_version": old_state.policy_version,
                "cache_salt": old_state.cache_salt,
            }
        )
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(index)
            raise
        finally:
            registry.complete_current()

    tasks = [asyncio.create_task(request(index)) for index in range(requests)]
    await wait_for_active(requests)
    started = time.perf_counter()
    quiesce = await registry.quiesce("abort", timeout_s=3.0)
    abort_elapsed_s = time.perf_counter() - started
    registration_blocked = False
    try:
        registry.register_current()
    except InFlightUpdateError:
        registration_blocked = True
    new_state = manager.update(weight_hash="inflight-v1", last_sync_step=1)
    registry.resume()
    await asyncio.gather(*tasks, return_exceptions=True)
    passed = (
        reject_error is not None
        and reject_preserved_request
        and quiesce.active_before == requests
        and quiesce.active_after == 0
        and quiesce.aborted == requests
        and sorted(cancelled) == list(range(requests))
        and registration_blocked
        and registry.accepting
        and registry.active_count == 0
        and all(row["policy_version"] == 0 for row in observations)
        and new_state.policy_version == 1
        and new_state.cache_salt != old_state.cache_salt
    )
    return {
        "pass": passed,
        "requests": requests,
        "reject": {
            "error": reject_error,
            "active_request_preserved": reject_preserved_request,
        },
        "abort": {
            **quiesce.to_dict(),
            "elapsed_s": abort_elapsed_s,
            "cancelled_request_ids": sorted(cancelled),
            "new_registration_blocked_during_commit_window": registration_blocked,
        },
        "old_policy": old_state.to_dict(),
        "request_observations": observations,
        "new_policy": new_state.to_dict(),
        "registry_after_resume": {
            "accepting": registry.accepting,
            "active": registry.active_count,
        },
        "validation_failures": [] if passed else ["in-flight abort transaction invariant failed"],
    }


def _run_inflight_abort(raw_dir: Path, *, requests: int) -> dict[str, Any]:
    case_dir = raw_dir / "inflight-abort"
    case_dir.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(_inflight_scenario(case_dir / "policy.json", requests))
    _save(case_dir / "case.json", result)
    return result


def _raw_manifest(raw_dir: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(raw_dir.rglob("*"))
        if path.is_file() and not path.name.endswith(".lock")
    ]


def _run_repeat(
    raw_dir: Path,
    context: Any,
    *,
    reader_processes: int,
    writes: int,
    contenders: int,
    inflight_requests: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    linearization = _run_reader_linearization(
        raw_dir,
        context,
        reader_count=reader_processes,
        writes=writes,
    )
    contention = _run_writer_contention(raw_dir, context, contenders=contenders)
    crash_recovery = _run_crash_recovery(raw_dir, context)
    hash_mismatch = _run_hash_mismatch(raw_dir)
    inflight_abort = _run_inflight_abort(raw_dir, requests=inflight_requests)
    for lock_path in raw_dir.rglob("*.lock"):
        lock_path.unlink(missing_ok=True)
    failures = []
    for name, result in (
        ("reader_linearization", linearization),
        ("writer_contention", contention),
        ("crash_recovery", crash_recovery),
        ("hash_mismatch", hash_mismatch),
        ("inflight_abort", inflight_abort),
    ):
        failures.extend(
            f"{name}: {failure}" for failure in result.get("validation_failures", [])
        )
    return {
        "pass": not failures,
        "elapsed_s": time.perf_counter() - started,
        "reader_linearization": linearization,
        "writer_contention": contention,
        "crash_recovery": crash_recovery,
        "hash_mismatch": hash_mismatch,
        "inflight_abort": inflight_abort,
        "validation_failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reader-processes", type=int, default=4)
    parser.add_argument("--writes", type=int, default=64)
    parser.add_argument("--contenders", type=int, default=8)
    parser.add_argument("--inflight-requests", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/g22_policy_cache_fault_injection.json"),
    )
    args = parser.parse_args()
    if min(
        args.repeats,
        args.reader_processes,
        args.writes,
        args.contenders,
        args.inflight_requests,
    ) <= 0:
        raise ValueError("all stress dimensions must be positive")
    provenance = capture_experiment_provenance(ROOT)
    if provenance["git"]["dirty"]:
        raise RuntimeError(
            "formal G22 run requires a clean implementation commit: "
            f"{provenance['git']['status_porcelain']}"
        )
    implementation_commit = str(provenance["git"]["commit"])
    raw_root = ROOT / "benchmarks/raw/g22_policy_cache" / implementation_commit[:12]
    if raw_root.exists():
        shutil.rmtree(raw_root)
    raw_root.mkdir(parents=True)
    context = mp.get_context("spawn")
    repeats = []
    validation_failures = []
    for repeat in range(1, args.repeats + 1):
        repeat_dir = raw_root / f"repeat-{repeat}"
        repeat_dir.mkdir()
        try:
            result = _run_repeat(
                repeat_dir,
                context,
                reader_processes=args.reader_processes,
                writes=args.writes,
                contenders=args.contenders,
                inflight_requests=args.inflight_requests,
            )
        except BaseException as exc:
            result = {
                "pass": False,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "traceback": traceback.format_exc(),
                "validation_failures": [f"repeat raised {type(exc).__name__}: {exc}"],
            }
            _save(repeat_dir / "failure.json", result)
        result["repeat"] = repeat
        result["raw_dir"] = str(repeat_dir.relative_to(ROOT))
        _save(repeat_dir / "repeat-result.json", result)
        result["raw_files"] = _raw_manifest(repeat_dir)
        repeats.append(result)
        validation_failures.extend(
            f"repeat-{repeat}: {failure}"
            for failure in result.get("validation_failures", [])
        )
    payload = {
        "schema_version": 1,
        "experiment": "G22 Policy Cache concurrency and crash fault injection",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": implementation_commit,
        "methodology": {
            "repeats": args.repeats,
            "process_start_method": "spawn",
            "reader_processes_per_repeat": args.reader_processes,
            "normal_commits_per_repeat": args.writes,
            "contending_writers_per_repeat": args.contenders,
            "inflight_requests_per_repeat": args.inflight_requests,
            "crash_phases": list(CRASH_PHASES),
            "hard_crash_primitive": f"os._exit({CRASH_EXIT_CODE})",
            "gpu_required": False,
            "reason_gpu_not_required": (
                "G22 validates the host control-plane commit, reader, abort, hash, "
                "and recovery invariants; physical GPU weight transfer is already "
                "covered by M4/G09/G13 and is not simulated here"
            ),
        },
        "provenance": provenance,
        "repeats": repeats,
        "aggregate": {
            "passing_repeats": sum(bool(row["pass"]) for row in repeats),
            "total_reader_observations": sum(
                row.get("reader_linearization", {}).get("total_observations", 0)
                for row in repeats
            ),
            "total_normal_commits": sum(
                row.get("reader_linearization", {}).get("commits", 0)
                for row in repeats
            ),
            "total_contention_conflicts": sum(
                row.get("writer_contention", {}).get("conflicts", 0)
                for row in repeats
            ),
            "total_hard_crashes": sum(
                len(row.get("crash_recovery", {}).get("cases", []))
                for row in repeats
            ),
            "total_hash_mismatches_rejected": sum(
                bool(row.get("hash_mismatch", {}).get("pass")) for row in repeats
            ),
            "total_inflight_requests_aborted": sum(
                row.get("inflight_abort", {}).get("abort", {}).get("aborted", 0)
                for row in repeats
            ),
            "repeat_elapsed_s": repeated_statistics(
                row["elapsed_s"] for row in repeats if "elapsed_s" in row
            ),
            "abort_elapsed_s": repeated_statistics(
                row["inflight_abort"]["abort"]["elapsed_s"]
                for row in repeats
                if row.get("inflight_abort", {}).get("pass")
            ),
        },
        "validation_failures": validation_failures,
        "pass": not validation_failures and len(repeats) == args.repeats,
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    _save(output, payload)
    print(json.dumps(payload["aggregate"], indent=2, ensure_ascii=False))
    print(output)
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
