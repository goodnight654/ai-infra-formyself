#!/usr/bin/env python3
"""Run formal Single/FSDP2 SFT, resume both, and compare numerical loss."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _run(command: list[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if completed.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-80:])
        raise RuntimeError(
            f"training command failed ({completed.returncode}): {' '.join(command)}\n{tail}"
        )


def _result(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten_mode(mode: str, first: dict[str, Any], resumed: dict[str, Any]) -> dict[str, Any]:
    steps = first["steps"] + resumed["steps"]
    return {
        "mode": mode,
        "losses": [float(step["loss"]) for step in steps],
        "step_records": steps,
        "initial_loss": first["initial_loss"],
        "final_hash": resumed["final_trainable_parameter_hash"],
        "resume_hash_match": resumed["resume_audit"]["hash_match"],
        "resume_load_time_s": resumed["resume_audit"]["load_time_s"],
        "checkpoint_save_time_s": resumed["checkpoint"]["save_time_s"],
        "checkpoint_bytes": resumed["checkpoint"]["checkpoint_bytes"],
        "mean_unique_tokens_per_s": statistics.fmean(
            float(step["unique_tokens_per_s"]) for step in steps
        ),
        "mean_compute_tokens_per_s": statistics.fmean(
            float(step["compute_tokens_per_s"]) for step in steps
        ),
        "peak_allocated_bytes": max(
            int(first["peak_allocated_bytes"]),
            int(resumed["peak_allocated_bytes"]),
        ),
        "peak_reserved_bytes": max(
            int(first["peak_reserved_bytes"]),
            int(resumed["peak_reserved_bytes"]),
        ),
        "activation_checkpointing": first["activation_checkpointing"],
        "fsdp2": first["fsdp2"],
        "lora": first["lora"],
        "invocation_artifacts": [first["result_path"], resumed["result_path"]],
        "profiler_communication_us_by_rank": [
            float(rank["profiler"]["communication_self_device_time_us"])
            for rank in first["rank_runtimes"]
        ],
    }


def _write_parquet(rows: list[dict[str, Any]], path: Path, root: Path) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError:
        for site_packages in (root.parent / ".venv-vllm/lib").glob("python*/site-packages"):
            sys.path.insert(0, str(site_packages))
        import pyarrow as pa
        import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist(rows), path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-stop", type=int, default=2)
    parser.add_argument("--final-stop", type=int, default=4)
    parser.add_argument("--keep-output", action="store_true")
    args = parser.parse_args()
    if not 0 < args.first_stop < args.final_stop:
        raise ValueError("require 0 < first-stop < final-stop")

    root = Path(__file__).resolve().parents[1]
    output_root = root / "outputs/m3"
    result_root = root / "artifacts/m3"
    raw_root = root / "benchmarks/raw/m3"
    processed_root = root / "benchmarks/processed"
    result_root.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)
    processed_root.mkdir(parents=True, exist_ok=True)
    names = {"single": "qwen-sft-single", "fsdp2": "qwen-sft-fsdp2"}
    configs = {
        "single": root / "configs/train/qwen_sft_single.yaml",
        "fsdp2": root / "configs/train/qwen_sft_fsdp2.yaml",
    }
    if not args.keep_output:
        for name in names.values():
            shutil.rmtree(output_root / name, ignore_errors=True)
            for old_result in result_root.glob(f"{name}-*.json"):
                old_result.unlink()

    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment["NCCL_P2P_DISABLE"] = "1"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    commands: list[dict[str, Any]] = []
    mode_results: dict[str, dict[str, Any]] = {}

    for mode in ("single", "fsdp2"):
        prefix = [sys.executable]
        if mode == "fsdp2":
            prefix += [
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
            ]
        prefix += ["-m", "kvforge.cli.main", "train", "--config", str(configs[mode])]
        first_command = prefix + ["--max-steps", str(args.first_stop)]
        first_log = raw_root / f"{mode}-initial.log"
        _run(first_command, cwd=root, env=environment, log_path=first_log)
        checkpoint = output_root / names[mode] / f"step-{args.first_stop:06d}"
        resume_command = prefix + [
            "--resume-from",
            str(checkpoint),
            "--max-steps",
            str(args.final_stop),
        ]
        resume_log = raw_root / f"{mode}-resume.log"
        _run(resume_command, cwd=root, env=environment, log_path=resume_log)
        commands.extend(
            [
                {"mode": mode, "phase": "initial", "command": first_command, "log": str(first_log)},
                {"mode": mode, "phase": "resume", "command": resume_command, "log": str(resume_log)},
            ]
        )
        first = _result(
            result_root
            / f"{names[mode]}-start000000-end{args.first_stop:06d}.json"
        )
        resumed = _result(
            result_root
            / f"{names[mode]}-start{args.first_stop:06d}-end{args.final_stop:06d}.json"
        )
        mode_results[mode] = _flatten_mode(mode, first, resumed)

    loss_deltas = [
        abs(single - fsdp)
        for single, fsdp in zip(
            mode_results["single"]["losses"],
            mode_results["fsdp2"]["losses"],
        )
    ]
    max_loss_delta = max(loss_deltas)
    summary = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _result(
            result_root / f"qwen-sft-single-start000000-end{args.first_stop:06d}.json"
        )["git_commit"],
        "experiment": "M3 Single vs FSDP2 replicated-batch numerical correctness and resume",
        "data_semantics": (
            "Both FSDP ranks intentionally receive the same batch so this is a numerical "
            "correctness experiment; unique token throughput does not claim data-parallel scaling."
        ),
        "first_stop": args.first_stop,
        "final_stop": args.final_stop,
        "commands": commands,
        "modes": mode_results,
        "loss_consistency": {
            "absolute_delta_by_step": loss_deltas,
            "max_absolute_delta": max_loss_delta,
            "tolerance": 1e-5,
            "pass": max_loss_delta <= 1e-5,
        },
        "final_parameter_hash_match": (
            mode_results["single"]["final_hash"]
            == mode_results["fsdp2"]["final_hash"]
        ),
        "resume_pass": all(
            result["resume_hash_match"] for result in mode_results.values()
        ),
    }
    if not summary["loss_consistency"]["pass"]:
        raise RuntimeError(f"Single/FSDP2 loss mismatch: {loss_deltas}")
    if not summary["final_parameter_hash_match"] or not summary["resume_pass"]:
        raise RuntimeError("parameter hash or resume verification failed")
    json_path = processed_root / "m3_training_summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = [
        {
            "mode": mode,
            "world_size": 1 if mode == "single" else 2,
            "activation_checkpointing": result["activation_checkpointing"],
            "mean_unique_tokens_per_s": result["mean_unique_tokens_per_s"],
            "mean_compute_tokens_per_s": result["mean_compute_tokens_per_s"],
            "peak_allocated_bytes": result["peak_allocated_bytes"],
            "peak_reserved_bytes": result["peak_reserved_bytes"],
            "checkpoint_bytes": result["checkpoint_bytes"],
            "resume_load_time_s": result["resume_load_time_s"],
            "checkpoint_save_time_s": result["checkpoint_save_time_s"],
            "final_loss": result["losses"][-1],
        }
        for mode, result in mode_results.items()
    ]
    parquet_path = processed_root / "m3_training_summary.parquet"
    _write_parquet(rows, parquet_path, root)
    print(f"wrote {json_path} and {parquet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
