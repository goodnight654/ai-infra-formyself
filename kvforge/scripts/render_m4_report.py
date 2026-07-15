#!/usr/bin/env python3
"""Validate M4 GRPO artifacts and render a compact audit summary/figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _hashes_match(run: dict) -> bool:
    initial = run["expected_initial_receiver_hash"]["sha256"]
    if initial != run["initial_receiver_hash"]["sha256"]:
        return False
    return all(
        step["expected_receiver_hash"]["sha256"]
        == step["receiver_hash"]["sha256"]
        for step in run["steps"]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/m4"))
    parser.add_argument(
        "--sleep-probe", type=Path, default=Path("artifacts/m4_sleep_probe.json")
    )
    parser.add_argument(
        "--environment", type=Path, default=Path("artifacts/m4_environment.json")
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("benchmarks/processed/m4_rl_system_summary.json"),
    )
    parser.add_argument(
        "--figure", type=Path, default=Path("figures/m4_grpo_weight_sync.png")
    )
    args = parser.parse_args()

    split_first = _load(
        args.artifact_dir / "qwen-grpo-split-start000000-end000001.json"
    )
    split_resume = _load(
        args.artifact_dir / "qwen-grpo-split-start000001-end000004.json"
    )
    colocate = _load(
        args.artifact_dir / "qwen-grpo-colocate-start000000-end000001.json"
    )
    sleep = _load(args.sleep_probe)
    environment = _load(args.environment)

    commits = {
        split_first["git_commit"], split_resume["git_commit"], colocate["git_commit"]
    }
    if len(commits) != 1:
        raise AssertionError(f"M4 artifacts span multiple implementation commits: {commits}")
    if not all(_hashes_match(run) for run in (split_first, split_resume, colocate)):
        raise AssertionError("at least one direct vLLM receiver hash differs from sender")
    if not split_resume["resume_audit"]["hash_match"]:
        raise AssertionError("GRPO checkpoint resume hash mismatch")

    split_steps = split_first["steps"] + split_resume["steps"]
    if [step["step"] for step in split_steps] != [1, 2, 3, 4]:
        raise AssertionError("expected contiguous Split steps 1..4")
    policy_versions = [step["policy"]["policy_version"] for step in split_steps]
    cache_salts = [step["policy"]["cache_salt"] for step in split_steps]
    if policy_versions != [1, 2, 3, 4] or len(set(cache_salts)) != 4:
        raise AssertionError("policy versions/cache salts are not unique and monotonic")
    if split_first["prefix_reset_count"] + split_resume["prefix_reset_count"] != 4:
        raise AssertionError("one prefix reset per Split update was not observed")

    split_sync = [step["sync"]["transfer_s"] for step in split_steps]
    split_rollout = [step["rollout_tokens_per_s"] for step in split_steps]
    colocate_step = colocate["steps"][0]
    before_sleep = sleep["samples"][0]["memory"]["used_mib"]
    lowest_sleep = min(
        sample["memory"]["used_mib"]
        for sample in sleep["samples"]
        if "sleeping" in sample["stage"]
    )

    summary = {
        "schema_version": 1,
        "implementation_commit": next(iter(commits)),
        "model": "Qwen2.5-0.5B-Instruct",
        "formal_optimizer_steps": 4,
        "correctness": {
            "direct_receiver_hash_match_all_syncs": True,
            "receiver_hash_checks": 8,
            "split_probe_changed_step_0_to_1": split_first["probe_text_changed"],
            "split_probe_before": split_first["probe_before"]["completion"],
            "split_probe_after_step_1": split_first["probe_after"]["completion"],
            "resume_trainable_hash_match": split_resume["resume_audit"]["hash_match"],
            "policy_versions": policy_versions,
            "unique_cache_salts": len(set(cache_salts)),
            "prefix_reset_count": 4,
        },
        "split": {
            "placement": "GPU0 trainer + GPU1 vLLM",
            "weight_transfer_backend": "NCCL",
            "steps": [
                {
                    "step": step["step"],
                    "reward_mean": step["reward_mean"],
                    "reward_std": step["reward_std"],
                    "rollout_tokens_per_s": step["rollout_tokens_per_s"],
                    "weight_transfer_s": step["sync"]["transfer_s"],
                    "reset_prefix_cache_s": step["lifecycle"]["reset_prefix_cache_s"],
                    "receiver_hash_match": step["expected_receiver_hash"]["sha256"]
                    == step["receiver_hash"]["sha256"],
                }
                for step in split_steps
            ],
            "mean_weight_transfer_s": mean(split_sync),
            "mean_rollout_tokens_per_s": mean(split_rollout),
            "peak_allocated_bytes": max(
                split_first["peak_allocated_bytes"], split_resume["peak_allocated_bytes"]
            ),
            "peak_reserved_bytes": max(
                split_first["peak_reserved_bytes"], split_resume["peak_reserved_bytes"]
            ),
            "final_policy_version": split_resume["policy"]["policy_version"],
            "final_policy_weight_hash": split_resume["policy"]["weight_hash"],
            "final_trainable_parameter_hash": split_resume[
                "final_trainable_parameter_hash"
            ],
        },
        "colocate": {
            "placement": "GPU0 trainer + GPU0 vLLM, separate processes",
            "weight_transfer_backend": "CUDA IPC",
            "weight_transfer_s": colocate_step["sync"]["transfer_s"],
            "configured_buffer_bytes": colocate_step["sync"]["configured_buffer_bytes"],
            "effective_buffer_bytes": colocate_step["sync"]["effective_buffer_bytes"],
            "largest_tensor_bytes": colocate_step["sync"]["largest_tensor_bytes"],
            "rollout_tokens_per_s": colocate_step["rollout_tokens_per_s"],
            "lifecycle_s": colocate_step["lifecycle"],
            "peak_allocated_bytes_trainer_process": colocate["peak_allocated_bytes"],
            "peak_reserved_bytes_trainer_process": colocate["peak_reserved_bytes"],
            "probe_changed_step_0_to_1": colocate["probe_text_changed"],
        },
        "sleep_mode": {
            "ready_before_mib": before_sleep,
            "minimum_sleeping_mib": lowest_sleep,
            "released_level1_mib": sleep["released_mib"]["level1"],
            "released_level2_mib": sleep["released_mib"]["level2"],
            "weights_only_mib": next(
                sample["memory"]["used_mib"]
                for sample in sleep["samples"]
                if sample["stage"] == "level2_weights_only"
            ),
            "latency_s": sleep["latency_s"],
        },
        "environment": environment,
        "evidence": {
            "split_first": str(split_first["result_path"]),
            "split_resume": str(split_resume["result_path"]),
            "colocate": str(colocate["result_path"]),
            "sleep_probe": str(args.sleep_probe),
        },
        "claim_boundaries": [
            "Four optimizer steps validate the closed loop, not convergence.",
            "Split reward is non-monotonic and falls at step 4.",
            "IPC is slower than NCCL in this implementation and workload; no universal backend ranking is claimed.",
            "Trainer peak CUDA memory excludes the colocated vLLM process; NVML sleep samples describe total device memory.",
        ],
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    step_numbers = [step["step"] for step in split_steps]
    rewards = [step["reward_mean"] for step in split_steps]
    axes[0].plot(step_numbers, rewards, marker="o", color="#0ea5e9")
    axes[0].set_title("Split GRPO reward (not monotonic)", weight="bold")
    axes[0].set_xlabel("Optimizer step")
    axes[0].set_ylabel("Group reward mean")
    axes[0].set_xticks(step_numbers)

    names = ["Split\nNCCL", "Colocate\nIPC"]
    sync_values = [mean(split_sync) * 1000, colocate_step["sync"]["transfer_s"] * 1000]
    bars = axes[1].bar(names, sync_values, color=["#22c55e", "#f97316"])
    axes[1].set_title("Full-weight payload transfer", weight="bold")
    axes[1].set_ylabel("milliseconds (lower is better)")
    for bar, value in zip(bars, sync_values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value * 1.03, f"{value:.1f}", ha="center")

    stages = [sample["stage"] for sample in sleep["samples"]]
    used = [sample["memory"]["used_mib"] for sample in sleep["samples"]]
    short = ["ready", "L1 sleep", "L1 wake", "L2 sleep", "weights", "L2 wake"]
    axes[2].plot(short, used, marker="o", color="#8b5cf6")
    axes[2].set_title("Colocate sleep lifecycle", weight="bold")
    axes[2].set_ylabel("device used memory (MiB)")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].annotate(
        f"release {before_sleep - lowest_sleep:,} MiB",
        xy=(1, lowest_sleep),
        xytext=(1.4, before_sleep * 0.55),
        arrowprops={"arrowstyle": "->"},
        fontsize=9,
    )
    assert len(stages) == len(short)

    figure.suptitle(
        "KVForge M4 — auditable GRPO, direct receiver hashes, NCCL/IPC and sleep",
        fontsize=13,
        weight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(args.summary)
    print(args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
