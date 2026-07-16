from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts/g20_model_scale_strategy.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def result() -> dict:
    assert ARTIFACT.is_file()
    return _load(ARTIFACT)


def test_g20_formal_result_is_clean_commit_bound(result: dict) -> None:
    assert result["schema_version"] == 1
    assert result["pass"] is True
    assert result["implementation_commit"] == "d5b914f6cd9126e54ed8a65b9239781caa397a3e"
    assert result["provenance"]["git"] == {
        "commit": result["implementation_commit"],
        "branch": "codex/kvforge-rl-vllm",
        "dirty": False,
        "status_porcelain": [],
    }
    assert result["methodology"]["repeats"] == 3
    assert result["methodology"]["network_access_used"] is False
    assert result["validation_failures"] == []


def test_live_hardware_is_two_equal_blackwell_gpus(result: dict) -> None:
    hardware = result["hardware"]
    assert hardware["gpu_count"] == 2
    assert hardware["per_gpu_total_bytes"] == 102_641_958_912
    assert [gpu["index"] for gpu in hardware["devices"]] == [0, 1]
    assert all(gpu["compute_capability"] == [12, 0] for gpu in hardware["devices"])
    assert all("RTX PRO 6000 Blackwell" in gpu["name"] for gpu in hardware["devices"])
    assert all(not gpu["compute_processes"] for gpu in hardware["devices"])


def test_local_inventory_has_exact_two_causal_lm_checkpoints(result: dict) -> None:
    inventory = result["local_checkpoint_inventory"]
    assert inventory["network_access_used"] is False
    assert inventory["complete_checkpoint_count"] == 4
    assert inventory["complete_causal_lm_count"] == 2
    causal = {
        row["repo_id"]: row
        for row in inventory["records"]
        if row.get("status") == "complete_local_checkpoint" and row.get("is_causal_lm")
    }
    assert set(causal) == {
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
    }
    assert causal["Qwen/Qwen2.5-0.5B-Instruct"]["parameter_count"] == 494_032_768
    assert causal["Qwen/Qwen2.5-0.5B-Instruct"]["weight_bytes_on_disk"] == 988_097_824
    assert causal["Qwen/Qwen2.5-1.5B-Instruct"]["parameter_count"] == 1_543_714_304
    assert causal["Qwen/Qwen2.5-1.5B-Instruct"]["weight_bytes_on_disk"] == 3_087_467_144


def test_twelve_fresh_runtime_cells_have_traceable_logs(result: dict) -> None:
    records = result["local_runtime_records"]
    assert len(records) == 12
    assert {
        (row["model_key"], row["mode"], row["repetition"])
        for row in records
    } == {
        (model, mode, repetition)
        for model in ("qwen2.5-0.5b", "qwen2.5-1.5b")
        for mode in ("single", "tp2")
        for repetition in (1, 2, 3)
    }
    for row in records:
        assert row["pass"] is True
        assert row["runtime_failure"] is None
        assert row["validation_failures"] == []
        assert row["startup_s"] > 0
        assert row["probe"]["text"]
        assert row["probe"]["token_ids"]
        raw = ROOT / row["record_path"]
        assert raw.is_file()
        assert _sha256(raw) == row["record_sha256"]
        assert row["engine_logs"]
        for log in row["engine_logs"]:
            path = ROOT / log["path"]
            assert path.is_file()
            assert path.stat().st_size == log["bytes"]
            assert _sha256(path) == log["sha256"]
        assert all(not gpu["compute_processes"] for gpu in row["nvml"]["baseline"])
        assert all(
            not gpu["compute_processes"] for gpu in row["nvml"]["after_shutdown"]
        )


def test_largest_local_model_proves_single_gpu_fit(result: dict) -> None:
    rows = {row["model_key"]: row for row in result["local_model_strategy"]}
    assert set(rows) == {"qwen2.5-0.5b", "qwen2.5-1.5b"}
    assert all(row["status"] == "runtime_single_and_tp2_verified" for row in rows.values())
    assert rows["qwen2.5-0.5b"]["kv_bf16_bytes_per_token"] == 12_288
    assert rows["qwen2.5-1.5b"]["kv_bf16_bytes_per_token"] == 28_672
    for row in rows.values():
        assert row["single"]["passes"] == 3
        assert row["tp2"]["passes"] == 3
        assert row["single"]["token_ids_exact_across_repeats"] is True
        assert row["tp2"]["token_ids_exact_across_repeats"] is True
    boundary = result["boundaries"]["single_gpu_fit_measured"]
    assert boundary["evidence_kind"] == "real_vllm_load_and_generate_three_fresh_repeats"
    assert boundary["model"]["model_key"] == "qwen2.5-1.5b"


def test_7b_70b_rows_are_explicitly_blocked_not_fabricated(result: dict) -> None:
    rows = result["nominal_7b_70b_strategy"]
    assert [row["nominal_parameter_count"] for row in rows] == [
        7_000_000_000,
        14_000_000_000,
        20_000_000_000,
        40_000_000_000,
        60_000_000_000,
        70_000_000_000,
    ]
    for row in rows:
        assert row["runtime_status"] == "blocked_missing_checkpoint"
        assert row["model_specific_checkpoint"] is None
        assert row["blocker"]["type"] == "missing_local_checkpoint"
        assert row["performance_status"] == "not_run"
        assert row["kv_capacity_status"] == "unknown_without_model_architecture"
    assert result["boundaries"]["unmeasured_7b_70b"] == {
        "status": "explicit_environment_blockers_recorded",
        "blocked_tier_count": 6,
        "reason": "no complete local 7B-70B causal LM checkpoint",
    }


def test_60b_is_a_rigorous_bf16_single_gpu_nonfit_floor(result: dict) -> None:
    by_id = {row["tier_id"]: row for row in result["nominal_7b_70b_strategy"]}
    assert by_id["medium_40b"]["bf16_single_boundary"].startswith("not_disqualified")
    sixty = by_id["large_60b"]["capacity_floors"]["bf16"]
    seventy = by_id["large_70b"]["capacity_floors"]["bf16"]
    assert sixty["weight_payload_floor_bytes"] == 120_000_000_000
    assert seventy["weight_payload_floor_bytes"] == 140_000_000_000
    assert sixty["single"]["physical_impossible_by_weight_floor"] is True
    assert seventy["single"]["physical_impossible_by_weight_floor"] is True
    assert sixty["tp2"]["physical_impossible_by_weight_floor"] is False
    boundary = result["boundaries"]["single_gpu_not_fit_proven"]
    assert boundary["evidence_kind"] == (
        "mathematical_bf16_weight_floor_above_generous_physical_total"
    )
    assert boundary["tier"]["tier_id"] == "large_60b"
    assert boundary["runtime_oom_claimed"] is False


def test_quantized_floors_do_not_claim_runtime_fit(result: dict) -> None:
    seventy = next(
        row for row in result["nominal_7b_70b_strategy"] if row["tier_id"] == "large_70b"
    )
    assert seventy["capacity_floors"]["fp8_or_int8"]["weight_payload_floor_bytes"] == 70_000_000_000
    assert seventy["capacity_floors"]["int4"]["weight_payload_floor_bytes"] == 35_000_000_000
    for format_result in seventy["capacity_floors"].values():
        assert format_result["interpretation"].startswith(
            "A floor above physical memory proves non-fit"
        )
        assert "quantization scales and metadata" in format_result["excluded_from_floor"]
