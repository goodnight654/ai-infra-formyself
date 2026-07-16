#!/usr/bin/env python3
"""Run one deterministic real GRPO update with PyTorch and Triton loss backends."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = (
    Path("configs/rl/qwen_g12_pytorch.yaml"),
    Path("configs/rl/qwen_g12_triton.yaml"),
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
    return subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(config_path: Path, raw_root: Path) -> dict[str, Any]:
    backend = config_path.stem.removeprefix("qwen_g12_")
    log_path = raw_root / f"{backend}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "rl",
            "--algorithm",
            "grpo",
            "--config",
            str(config_path),
            "--max-steps",
            "1",
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"{backend} trainer failed with {completed.returncode}; log={log_path}"
        )
    result_dir = ROOT / f"artifacts/g12/training/{backend}"
    results = list(result_dir.glob("*-start000000-end000001.json"))
    if len(results) != 1:
        raise RuntimeError(f"expected one {backend} result, got {results}")
    result = json.loads(results[0].read_text(encoding="utf-8"))
    checkpoint = Path(result["checkpoint"]["path"]) / "checkpoint.pt"
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    replay = ROOT / f"benchmarks/raw/g12/training/{backend}-rollouts.jsonl"
    return {
        "backend": backend,
        "config_path": str(config_path),
        "returncode": completed.returncode,
        "log": str(log_path),
        "log_sha256": _sha256(log_path),
        "result_path": str(results[0].relative_to(ROOT)),
        "result": result,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(checkpoint),
        "replay": str(replay.relative_to(ROOT)),
        "replay_sha256": _sha256(replay),
    }


def _adapter_state(record: dict[str, Any]) -> dict[str, torch.Tensor]:
    payload = torch.load(
        ROOT / record["checkpoint"],
        map_location="cpu",
        weights_only=False,
    )
    return payload["adapter_state"]


def _compare(pytorch_record: dict[str, Any], triton_record: dict[str, Any]) -> dict[str, Any]:
    pytorch_result = pytorch_record["result"]
    triton_result = triton_record["result"]
    pytorch_step = pytorch_result["steps"][0]
    triton_step = triton_result["steps"][0]
    pytorch_state = _adapter_state(pytorch_record)
    triton_state = _adapter_state(triton_record)
    failures: list[str] = []
    if set(pytorch_state) != set(triton_state):
        failures.append("adapter_key_mismatch")
    max_abs = 0.0
    delta_l2_squared = 0.0
    reference_l2_squared = 0.0
    per_tensor: dict[str, Any] = {}
    for name in sorted(set(pytorch_state) & set(triton_state)):
        reference = pytorch_state[name].float()
        candidate = triton_state[name].float()
        delta = candidate - reference
        tensor_max = float(delta.abs().max())
        tensor_delta_l2 = float(torch.linalg.vector_norm(delta))
        tensor_reference_l2 = float(torch.linalg.vector_norm(reference))
        max_abs = max(max_abs, tensor_max)
        delta_l2_squared += tensor_delta_l2**2
        reference_l2_squared += tensor_reference_l2**2
        per_tensor[name] = {
            "shape": list(reference.shape),
            "max_abs_error": tensor_max,
            "l2_error": tensor_delta_l2,
        }
    l2_relative = delta_l2_squared**0.5 / max(reference_l2_squared**0.5, 1e-12)
    loss_abs = abs(float(pytorch_step["loss"]) - float(triton_step["loss"]))
    reward_abs = abs(
        float(pytorch_step["reward_mean"]) - float(triton_step["reward_mean"])
    )
    replay_match = pytorch_record["replay_sha256"] == triton_record["replay_sha256"]
    # Replay files include backend-independent rollout content but also the
    # config name/path context can differ; compare semantic rollout fields too.
    def semantic_replay(path: str) -> list[dict[str, Any]]:
        rows = []
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows.append(
                {
                    key: row.get(key)
                    for key in (
                        "prompt_index",
                        "generation_index",
                        "prompt",
                        "completion",
                        "completion_tokens",
                        "token_ids",
                        "reward",
                        "reward_components",
                    )
                }
            )
        return rows

    replay_semantic_match = semantic_replay(pytorch_record["replay"]) == semantic_replay(
        triton_record["replay"]
    )
    if not replay_semantic_match:
        failures.append("rollout_or_reward_mismatch")
    if loss_abs > 5e-6:
        failures.append("training_loss_mismatch")
    if reward_abs != 0:
        failures.append("reward_mismatch")
    if max_abs > 5e-6:
        failures.append("adapter_max_abs_error")
    if l2_relative > 1e-6:
        failures.append("adapter_l2_relative_error")
    return {
        "loss": {
            "pytorch": pytorch_step["loss"],
            "triton": triton_step["loss"],
            "abs_error": loss_abs,
        },
        "reward_mean": {
            "pytorch": pytorch_step["reward_mean"],
            "triton": triton_step["reward_mean"],
            "abs_error": reward_abs,
        },
        "rollout_replay_byte_hash_match": replay_match,
        "rollout_replay_semantic_match": replay_semantic_match,
        "adapter": {
            "pytorch_hash": pytorch_result["final_trainable_parameter_hash"],
            "triton_hash": triton_result["final_trainable_parameter_hash"],
            "exact_hash_match": (
                pytorch_result["final_trainable_parameter_hash"]
                == triton_result["final_trainable_parameter_hash"]
            ),
            "max_abs_error": max_abs,
            "l2_relative_error": l2_relative,
            "per_tensor": per_tensor,
        },
        "step_update_s": {
            "pytorch": pytorch_step["update_s"],
            "triton": triton_step["update_s"],
            "speedup": pytorch_step["update_s"] / triton_step["update_s"],
            "single_sample_not_a_performance_gate": True,
        },
        "failures": failures,
        "pass": not failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs=2, type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument(
        "--raw-root", type=Path, default=Path("benchmarks/raw/g12/training/logs")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/g12_triton_training_parity.json"),
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=Path("benchmarks/processed/g12_triton_training_parity.json"),
    )
    args = parser.parse_args()
    if any(path.exists() for path in (args.raw_root, args.output, args.processed_output)):
        parser.error("formal G12 training parity outputs already exist")
    dirty = _worktree_status()
    if dirty:
        parser.error(
            "formal G12 training parity requires a clean commit; dirty entries: "
            + ", ".join(dirty[:10])
        )
    records = [_run(path, args.raw_root) for path in args.configs]
    by_backend = {record["backend"]: record for record in records}
    if set(by_backend) != {"pytorch", "triton"}:
        parser.error(f"configs must resolve to pytorch/triton, got {sorted(by_backend)}")
    comparison = _compare(by_backend["pytorch"], by_backend["triton"])
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": _git_commit(),
        "experiment": "G12 real one-step GRPO PyTorch/Triton integration parity",
        "methodology": {
            "model": "Qwen2.5-0.5B-Instruct",
            "fresh_process_per_backend": True,
            "same_seed": 20260716,
            "prompts": 2,
            "generations_per_prompt": 4,
            "max_completion_tokens": 24,
            "rollout_backend": "transformers",
            "weight_transfer": "none",
            "optimizer_steps": 1,
            "performance_boundary": (
                "single end-to-end step is integration evidence only; formal kernel "
                "performance comes from g12_triton_grpo_loss_matrix.json"
            ),
        },
        "records": records,
        "comparison": comparison,
        "validation_failures": comparison["failures"],
        "pass": comparison["pass"],
    }
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.processed_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    args.processed_output.write_text(serialized, encoding="utf-8")
    print(json.dumps(comparison, indent=2, ensure_ascii=False), flush=True)
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
