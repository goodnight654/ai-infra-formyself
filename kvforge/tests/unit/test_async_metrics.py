from __future__ import annotations

from kvforge.rl.async_metrics import summarize_g10_records


def record(mode: str, repeat: int) -> dict:
    lags = [0, 0] if mode == "synchronous" else [0, 1]
    steps = []
    for index, lag in enumerate(lags, start=1):
        steps.append(
            {
                "step": index,
                "policy_lag": lag,
                "loss": 0.1,
                "reward_mean": 1.2,
                "rollout_tokens_per_s": 100.0,
                "update_s": 0.2,
                "behavior_log_probs_source": "vllm_generation_response",
                "receiver_hash": {"sha256": f"hash-{index}"},
                "expected_receiver_hash": {"sha256": f"hash-{index}"},
                "prefetch": (
                    {"rollout_trainer_overlap_s": 0.1}
                    if mode == "asynchronous_prefetch" and index == 1
                    else None
                ),
            }
        )
    return {
        "mode": mode,
        "repeat": repeat,
        "status": "ok",
        "lifecycle_nvml": {"0": {}, "1": {}},
        "result": {
            "rollout_schedule": mode,
            "steps": steps,
            "policy_lag_sequence": lags,
            "max_policy_lag": 0 if mode == "synchronous" else 1,
            "max_observed_policy_lag": max(lags),
            "initial_hash_match": True,
            "prefix_reset_count": 2,
            "training_wall_s": 4.0 if mode == "synchronous" else 3.0,
            "optimizer_steps_per_s": 0.5 if mode == "synchronous" else 2 / 3,
            "rollout_tokens_per_training_wall_s": 30.0 if mode == "synchronous" else 40.0,
            "exact_answer_rate": 0.75,
            "reward_mean": 1.2,
            "rollout_trainer_overlap_s": 0.0 if mode == "synchronous" else 0.1,
            "peak_allocated_bytes": 1000,
        },
    }


def test_g10_summary_accepts_complete_correct_matrix() -> None:
    records = [record(mode, repeat) for mode in ("synchronous", "asynchronous_prefetch") for repeat in (1, 2)]
    summary = summarize_g10_records(records, repeats=2, steps=2)

    assert summary["pass"] is True
    assert summary["matrix_complete"] is True
    assert summary["comparison"]["optimizer_steps_per_s"]["absolute_delta"] > 0


def test_g10_summary_rejects_missing_overlap_and_wrong_lag() -> None:
    records = [record("synchronous", 1), record("asynchronous_prefetch", 1)]
    records[1]["result"]["policy_lag_sequence"] = [0, 0]
    records[1]["result"]["rollout_trainer_overlap_s"] = 0.0
    summary = summarize_g10_records(records, repeats=1, steps=2)

    assert summary["pass"] is False
    assert any("lag sequence" in failure for failure in summary["validation_failures"])
    assert any("no measured" in failure for failure in summary["validation_failures"])


def test_g10_summary_preserves_valid_negative_quality_result() -> None:
    records = [record("synchronous", 1), record("asynchronous_prefetch", 1)]
    records[1]["result"]["exact_answer_rate"] = 0.25
    records[1]["result"]["reward_mean"] = 0.5

    summary = summarize_g10_records(records, repeats=1, steps=2)

    assert summary["experiment_complete"] is True
    assert summary["pass"] is True
    assert summary["deployment_gate_pass"] is False
    assert len(summary["quality_gate_failures"]) == 2
    assert summary["validation_failures"] == []
