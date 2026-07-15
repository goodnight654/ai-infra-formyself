#!/usr/bin/env python3
"""Run G04 DDP, G05 QLoRA, and G06 torch.compile acceptance matrices."""

from __future__ import annotations

import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _run(command: list[str], *, root: Path, env: dict[str, str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=root,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if completed.returncode:
        tail = "\n".join(log.read_text(encoding="utf-8").splitlines()[-100:])
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(command)}\n{tail}"
        )


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _result_path(root: Path, group: str, name: str, start: int, end: int) -> Path:
    return root / f"artifacts/{group}/{name}-start{start:06d}-end{end:06d}.json"


def _two_phase(
    *,
    root: Path,
    config: Path,
    group: str,
    name: str,
    distributed: bool,
    env: dict[str, str],
    log_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    prefix = [sys.executable]
    if distributed:
        prefix.extend(
            [
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
            ]
        )
    prefix.extend(["-m", "kvforge.cli.main", "train", "--config", str(config)])
    initial_command = prefix + ["--max-steps", "2"]
    initial_log = log_root / f"{name}-initial.log"
    _run(initial_command, root=root, env=env, log=initial_log)
    checkpoint = root / f"outputs/{group}/{name}/step-000002"
    resume_command = prefix + [
        "--resume-from",
        str(checkpoint),
        "--max-steps",
        "4",
    ]
    resume_log = log_root / f"{name}-resume.log"
    _run(resume_command, root=root, env=env, log=resume_log)
    return (
        _read(_result_path(root, group, name, 0, 2)),
        _read(_result_path(root, group, name, 2, 4)),
        [
            {"phase": "initial", "command": initial_command, "log": str(initial_log)},
            {"phase": "resume", "command": resume_command, "log": str(resume_log)},
        ],
    )


def _flatten(first: dict[str, Any], resumed: dict[str, Any]) -> dict[str, Any]:
    steps = first["steps"] + resumed["steps"]
    return {
        "losses": [float(item["loss"]) for item in steps],
        "steps": steps,
        "initial_loss": float(first["initial_loss"]),
        "final_hash": resumed["final_trainable_parameter_hash"],
        "resume_hash_match": bool(resumed["resume_audit"]["hash_match"]),
        "rank_hash_match": bool(
            first["rank_trainable_parameter_hash_match"]
            and resumed["rank_trainable_parameter_hash_match"]
        ),
        "mean_compute_tokens_per_s": statistics.fmean(
            float(item["compute_tokens_per_s"]) for item in steps
        ),
        "mean_unique_tokens_per_s": statistics.fmean(
            float(item["unique_tokens_per_s"]) for item in steps
        ),
        "peak_allocated_bytes": max(
            int(first["peak_allocated_bytes"]), int(resumed["peak_allocated_bytes"])
        ),
        "peak_reserved_bytes": max(
            int(first["peak_reserved_bytes"]), int(resumed["peak_reserved_bytes"])
        ),
        "profiler_communication_us_by_rank": [
            float(rank["profiler"]["communication_self_device_time_us"])
            for rank in first["rank_runtimes"]
        ],
        "checkpoint_bytes": int(resumed["checkpoint"]["checkpoint_bytes"]),
        "result_artifacts": [first["result_path"], resumed["result_path"]],
        "qlora": first["qlora"],
        "ddp": first["ddp"],
    }


def _single_phase(
    *,
    root: Path,
    config: Path,
    group: str,
    name: str,
    env: dict[str, str],
    log_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    command = [
        sys.executable,
        "-m",
        "kvforge.cli.main",
        "train",
        "--config",
        str(config),
        "--max-steps",
        "4",
    ]
    log = log_root / f"{name}.log"
    _run(command, root=root, env=env, log=log)
    return _read(_result_path(root, group, name, 0, 4)), {
        "command": command,
        "log": str(log),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    log_root = root / "benchmarks/raw/g04_g06"
    for group in ("g04", "g05", "g06"):
        shutil.rmtree(root / f"outputs/{group}", ignore_errors=True)
        shutil.rmtree(root / f"artifacts/{group}", ignore_errors=True)
    shutil.rmtree(log_root, ignore_errors=True)
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment["NCCL_P2P_DISABLE"] = "1"
    environment["TOKENIZERS_PARALLELISM"] = "false"

    single_first, single_resumed, single_commands = _two_phase(
        root=root,
        config=root / "configs/train/qwen_sft_g04_single.yaml",
        group="g04",
        name="qwen-sft-g04-single",
        distributed=False,
        env=environment,
        log_root=log_root,
    )
    ddp_first, ddp_resumed, ddp_commands = _two_phase(
        root=root,
        config=root / "configs/train/qwen_sft_ddp.yaml",
        group="g04",
        name="qwen-sft-ddp",
        distributed=True,
        env=environment,
        log_root=log_root,
    )
    qlora_first, qlora_resumed, qlora_commands = _two_phase(
        root=root,
        config=root / "configs/train/qwen_sft_qlora.yaml",
        group="g05",
        name="qwen-sft-qlora",
        distributed=False,
        env=environment,
        log_root=log_root,
    )
    eager, eager_command = _single_phase(
        root=root,
        config=root / "configs/train/qwen_sft_g06_eager.yaml",
        group="g06",
        name="qwen-sft-g06-eager",
        env=environment,
        log_root=log_root,
    )
    compiled, compile_command = _single_phase(
        root=root,
        config=root / "configs/train/qwen_sft_g06_compile.yaml",
        group="g06",
        name="qwen-sft-g06-compile",
        env=environment,
        log_root=log_root,
    )

    single = _flatten(single_first, single_resumed)
    ddp = _flatten(ddp_first, ddp_resumed)
    qlora = _flatten(qlora_first, qlora_resumed)
    loss_deltas = [abs(left - right) for left, right in zip(single["losses"], ddp["losses"])]
    g04 = {
        "schema_version": 1,
        "implementation_commit": single_first["git_commit"],
        "experiment": "G04 Single vs two-GPU DDP replicated-batch correctness",
        "data_semantics": (
            "Both DDP ranks intentionally receive the same batch for numerical comparison; "
            "unique-token throughput is not a data-scaling claim."
        ),
        "commands": {"single": single_commands, "ddp": ddp_commands},
        "single": single,
        "ddp": ddp,
        "absolute_loss_delta_by_step": loss_deltas,
        "max_absolute_loss_delta": max(loss_deltas),
        "loss_tolerance": 1e-5,
        "loss_match": max(loss_deltas) <= 1e-5,
        "final_parameter_hash_match": single["final_hash"] == ddp["final_hash"],
        "resume_pass": single["resume_hash_match"] and ddp["resume_hash_match"],
        "rank_hash_pass": single["rank_hash_match"] and ddp["rank_hash_match"],
    }
    g04["pass"] = all(
        g04[key]
        for key in (
            "loss_match",
            "final_parameter_hash_match",
            "resume_pass",
            "rank_hash_pass",
        )
    )
    finite_losses = all(math.isfinite(value) for value in qlora["losses"])
    g05 = {
        "schema_version": 1,
        "implementation_commit": qlora_first["git_commit"],
        "experiment": "G05 NF4 double-quantized QLoRA load, train, checkpoint, and resume",
        "commands": qlora_commands,
        "qlora": qlora,
        "bf16_lora_peak_allocated_bytes": single["peak_allocated_bytes"],
        "qlora_peak_allocated_bytes": qlora["peak_allocated_bytes"],
        "peak_allocated_reduction_bytes": (
            single["peak_allocated_bytes"] - qlora["peak_allocated_bytes"]
        ),
        "finite_losses": finite_losses,
        "actual_linear4bit_modules": qlora["qlora"]["linear4bit_module_count"],
        "resume_pass": qlora["resume_hash_match"],
        "rank_hash_pass": qlora["rank_hash_match"],
    }
    g05["pass"] = bool(
        finite_losses
        and g05["actual_linear4bit_modules"] > 0
        and g05["resume_pass"]
        and g05["rank_hash_pass"]
    )

    eager_losses = [float(item["loss"]) for item in eager["steps"]]
    compiled_losses = [float(item["loss"]) for item in compiled["steps"]]
    compile_loss_deltas = [
        abs(left - right) for left, right in zip(eager_losses, compiled_losses)
    ]
    eager_steady = statistics.fmean(float(item["step_time_s"]) for item in eager["steps"])
    compiled_steady = statistics.fmean(
        float(item["step_time_s"]) for item in compiled["steps"]
    )
    numerical_probe = compiled["torch_compile"]["numerical_probe"]
    numerical_probe_pass = bool(
        numerical_probe["relative_loss_error"] <= 0.0001
        and numerical_probe["gradient_l2_relative_error"] <= 0.01
    )
    g06 = {
        "schema_version": 1,
        "implementation_commit": eager["git_commit"],
        "experiment": "G06 SFT eager vs torch.compile inductor",
        "commands": {"eager": eager_command, "compile": compile_command},
        "eager_result": eager["result_path"],
        "compiled_result": compiled["result_path"],
        "eager_losses": eager_losses,
        "compiled_losses": compiled_losses,
        "absolute_loss_delta_by_step": compile_loss_deltas,
        "max_absolute_loss_delta": max(compile_loss_deltas),
        "precision_scope": "FP32 eager attention for the formal numerical gate",
        "training_trajectory_scope": (
            "reported as an FP32 optimizer trajectory after the same-batch numerical gate; "
            "the rejected BF16 compile attempts are preserved as separate failure artifacts"
        ),
        "numerical_probe": numerical_probe,
        "numerical_probe_tolerances": {
            "relative_loss_error": 0.0001,
            "gradient_l2_relative_error": 0.01,
        },
        "numerical_probe_pass": numerical_probe_pass,
        "final_parameter_hash_match": (
            eager["final_trainable_parameter_hash"]
            == compiled["final_trainable_parameter_hash"]
        ),
        "eager_model_load_s": eager["model_load_s"],
        "compiled_model_load_s": compiled["model_load_s"],
        "compile_wrap_s": compiled["torch_compile"]["wrap_time_s"],
        "eager_first_step_s": eager["steps"][0]["step_time_s"],
        "compiled_first_step_s": compiled["steps"][0]["step_time_s"],
        "eager_steady_step_mean_s": eager_steady,
        "compiled_steady_step_mean_s": compiled_steady,
        "steady_step_speedup": eager_steady / compiled_steady,
        "peak_allocated_bytes": {
            "eager": eager["peak_allocated_bytes"],
            "compile": compiled["peak_allocated_bytes"],
        },
        "compile_config": compiled["torch_compile"],
    }
    g06["pass"] = bool(
        numerical_probe_pass
        and all(math.isfinite(value) for value in compiled_losses)
    )

    generated = datetime.now(timezone.utc).isoformat()
    for payload in (g04, g05, g06):
        payload["generated_at_utc"] = generated
    output_map = {
        root / "artifacts/g04_ddp_training.json": g04,
        root / "artifacts/g05_qlora_training.json": g05,
        root / "artifacts/g06_torch_compile_training.json": g06,
    }
    for output, payload in output_map.items():
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    processed = root / "benchmarks/processed/g04_g06_training_extensions.json"
    processed.write_text(
        json.dumps({"g04": g04, "g05": g05, "g06": g06}, indent=2) + "\n",
        encoding="utf-8",
    )
    failed = [name for name, payload in (("g04", g04), ("g05", g05), ("g06", g06)) if not payload["pass"]]
    if failed:
        raise RuntimeError(f"training extension gates failed: {failed}")
    print(json.dumps({name: payload for name, payload in (("g04", g04), ("g05", g05), ("g06", g06))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
