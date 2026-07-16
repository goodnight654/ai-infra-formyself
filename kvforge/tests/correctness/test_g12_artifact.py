from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "artifacts/g12_triton_grpo_loss_matrix.json"
TRAINING = ROOT / "artifacts/g12_triton_training_parity.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_g12_formal_loss_matrix_and_raw_timings_are_consistent() -> None:
    payload = json.loads(MATRIX.read_text(encoding="utf-8"))
    assert payload["pass"] is True
    assert payload["experiment_complete"] is True
    assert payload["matrix_complete"] is True
    assert payload["deployment_gate_pass"] is True
    assert payload["validation_failures"] == []
    assert payload["deployment_gate_failures"] == []
    assert payload["expected_cases"] == payload["actual_cases"] == 8
    assert payload["implementation_commit"] == (
        "ea2b4885db2605ec26cdbab4c3cf5eab5db4b5e9"
    )
    assert payload["runtime_provenance"]["torch"] == "2.11.0+cu129"
    assert payload["runtime_provenance"]["triton"] == "3.6.0"
    assert "RTX PRO 6000" in payload["runtime_provenance"]["gpu"]["name"]

    names = set()
    large_speedups = []
    large_memory_savings = []
    for record in payload["records"]:
        name = record["case"]["name"]
        assert name not in names
        names.add(name)
        assert record["numeric"]["pass"] is True
        assert record["numeric"]["failures"] == []
        assert record["numeric"]["loss_abs_error"] <= 5e-6
        assert record["numeric"]["gradient_max_abs_error"] <= 5e-6
        assert record["numeric"]["gradient_l2_relative_error"] <= 1e-5
        assert record["comparison"]["forward_backward_speedup"] > 1.0
        assert record["comparison"]["peak_allocated_savings_bytes"] > 0
        numel = int(record["case"]["batch"]) * int(record["case"]["tokens"])
        if numel >= 32_000:
            large_speedups.append(record["comparison"]["forward_backward_speedup"])
            large_memory_savings.append(
                record["comparison"]["peak_allocated_savings_bytes"]
            )
    assert len(large_speedups) == len(large_memory_savings) == 4
    assert all(value > 1.0 for value in large_speedups)
    assert all(value > 0 for value in large_memory_savings)

    raw = ROOT / payload["raw_timing_artifact"]
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8 * 2 * 5
    counts = Counter((row["case"], row["backend"]) for row in rows)
    assert set(counts) == {(name, backend) for name in names for backend in ("pytorch", "triton")}
    assert set(counts.values()) == {5}
    assert all(float(row["forward_backward_ms"]) > 0 for row in rows)

    processed = ROOT / "benchmarks/processed/g12_triton_grpo_loss_matrix.json"
    assert MATRIX.read_bytes() == processed.read_bytes()
    failed_attempt = json.loads(
        (ROOT / "artifacts/g12_relative_config_provenance_failure.json").read_text(
            encoding="utf-8"
        )
    )
    assert failed_attempt["formal_result"] is False
    assert failed_attempt["status"] == "runner_error_before_artifact_write"


def test_g12_real_qwen_training_parity_and_evidence_are_consistent() -> None:
    payload = json.loads(TRAINING.read_text(encoding="utf-8"))
    assert payload["pass"] is True
    assert payload["validation_failures"] == []
    assert payload["implementation_commit"] == (
        "a168875d7c3b31100a5921d0c47c466375613e15"
    )
    comparison = payload["comparison"]
    assert comparison["pass"] is True
    assert comparison["failures"] == []
    assert comparison["loss"]["abs_error"] <= 5e-6
    assert comparison["reward_mean"]["abs_error"] == 0
    assert comparison["rollout_replay_semantic_match"] is True
    assert comparison["adapter"]["exact_hash_match"] is True
    assert comparison["adapter"]["max_abs_error"] == 0
    assert comparison["adapter"]["l2_relative_error"] == 0
    assert len(comparison["adapter"]["per_tensor"]) == 96
    assert all(
        item["max_abs_error"] == 0 and item["l2_error"] == 0
        for item in comparison["adapter"]["per_tensor"].values()
    )
    assert comparison["step_update_s"]["single_sample_not_a_performance_gate"] is True

    records = {record["backend"]: record for record in payload["records"]}
    assert set(records) == {"pytorch", "triton"}
    semantic_rows: dict[str, list[dict[str, object]]] = {}
    semantic_keys = (
        "prompt_index",
        "generation_index",
        "prompt",
        "completion",
        "completion_tokens",
        "token_ids",
        "reward",
        "reward_components",
    )
    for backend, record in records.items():
        log = ROOT / record["log"]
        replay = ROOT / record["replay"]
        result = ROOT / record["result_path"]
        assert log.is_file() and replay.is_file() and result.is_file()
        assert _sha256(log) == record["log_sha256"]
        assert _sha256(replay) == record["replay_sha256"]
        assert len(record["checkpoint_sha256"]) == 64
        result_payload = json.loads(result.read_text(encoding="utf-8"))
        assert result_payload == record["result"]
        assert result_payload["git_commit"] == payload["implementation_commit"]
        assert result_payload["steps"][0]["grpo_loss_backend"] == backend
        if backend == "triton":
            assert result_payload["environment"]["triton"] == "3.6.0"
        else:
            assert result_payload["environment"]["triton"] is None
        replay_rows = [
            json.loads(line) for line in replay.read_text(encoding="utf-8").splitlines()
        ]
        assert len(replay_rows) == 8
        semantic_rows[backend] = [
            {key: row.get(key) for key in semantic_keys} for row in replay_rows
        ]
    assert semantic_rows["pytorch"] == semantic_rows["triton"]

    processed = ROOT / "benchmarks/processed/g12_triton_training_parity.json"
    assert TRAINING.read_bytes() == processed.read_bytes()
    failed_attempt_path = ROOT / "artifacts/g12_training_attempt1_lora_dtype_failure.json"
    failed_attempt = json.loads(failed_attempt_path.read_text(encoding="utf-8"))
    assert failed_attempt["formal_result"] is False
    assert failed_attempt["status"] == "pytorch_baseline_failed_before_training_step"
    assert _sha256(ROOT / failed_attempt["preserved_log"]) == failed_attempt[
        "preserved_log_sha256"
    ]
    assert _sha256(ROOT / failed_attempt["preserved_partial_policy_state"]) == failed_attempt[
        "preserved_partial_policy_state_sha256"
    ]
