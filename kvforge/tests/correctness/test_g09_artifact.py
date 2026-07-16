from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts/g09_fsdp2_tp2_colocate.json"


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


def test_g09_is_bound_to_a_clean_three_repeat_commit(result: dict) -> None:
    assert result["schema_version"] == 1
    assert result["pass"] is True
    assert result["implementation_commit"] == "ebc8635b8fe3536272b2aeba2eea956471800925"
    assert result["provenance"]["git"] == {
        "commit": result["implementation_commit"],
        "branch": "codex/kvforge-rl-vllm",
        "dirty": False,
        "status_porcelain": [],
    }
    assert result["methodology"]["repeats"] == 3
    assert result["methodology"]["physical_gpus"] == [0, 1]
    assert result["methodology"]["sleep_level"] == 1
    assert result["validation_failures"] == []


def test_every_repeat_has_traceable_raw_evidence(result: dict) -> None:
    records = result["records"]
    assert len(records) == 3
    assert [record["repetition"] for record in records] == [1, 2, 3]
    for record in records:
        assert record["pass"] is True
        assert record["validation_failures"] == []
        assert record["runtime_failure"] is None
        assert record["implementation_commit"] == result["implementation_commit"]
        for artifact in record["raw_artifacts"].values():
            path = ROOT / artifact["path"]
            assert path.is_file()
            assert _sha256(path) == artifact["sha256"]
        for output in record["training_output_files"]:
            path = ROOT / output["path"]
            assert path.is_file()
            assert path.stat().st_size == output["bytes"]
            assert _sha256(path) == output["sha256"]


def test_tp2_hash_and_deterministic_probe_survive_lifecycle(result: dict) -> None:
    for record in result["records"]:
        before = record["tp_identity_before"]
        after = record["tp_identity_after"]
        assert record["tp_identity_exact"] is True
        assert before == after
        assert before["worker_count"] == 2
        assert before["devices"] == ["0", "1"]
        assert before["parameter_tensors_total"] == 340
        assert before["bytes_total"] == 988_153_344
        assert len({worker["sha256"] for worker in before["workers"]}) == 2
        assert record["probe_text_exact"] is True
        assert record["probe_token_ids_exact"] is True
        assert record["probe_before"]["text"] == record["probe_after"]["text"]
        assert record["probe_before"]["token_ids"] == record["probe_after"]["token_ids"]
        assert record["sleep_state_after_sleep"]["is_sleeping"] is True
        assert record["sleep_state_after_wake"]["is_sleeping"] is False


def test_both_gpus_release_memory_and_run_real_fsdp2(result: dict) -> None:
    for record in result["records"]:
        for gpu in ("0", "1"):
            memory = record["memory_evidence"]["by_gpu"][gpu]
            assert memory["vllm_sleep_released_bytes"] > 9 * 1024**3
            assert memory["fsdp2_increase_over_sleep_bytes"] > 2 * 1024**3
            assert memory["fsdp2_peak_observed_bytes"] > 4 * 1024**3
        training = record["training"]
        assert training["git_commit"] == result["implementation_commit"]
        assert training["mode"] == "fsdp2"
        assert training["world_size"] == 2
        assert training["fsdp2"] == {
            "enabled": True,
            "api": "torch.distributed.fsdp.fully_shard (FSDP2)",
            "world_size": 2,
            "sharded_layers": 24,
            "param_dtype": "bfloat16",
            "reduce_dtype": "float32",
        }
        assert training["rank_trainable_parameter_hash_match"] is True
        assert {rank["device"] for rank in training["rank_runtimes"]} == {
            "cuda:0",
            "cuda:1",
        }
        assert all(
            rank["profiler"]["communication_self_device_time_us"] > 0
            for rank in training["rank_runtimes"]
        )


def test_step_and_phase_timelines_are_nested_and_monotonic(result: dict) -> None:
    required = [
        "server_starting",
        "vllm_ready_before",
        "vllm_sleeping",
        "fsdp2_active",
        "fsdp2_complete",
        "vllm_waking",
        "vllm_ready_after",
        "complete",
    ]
    for record in result["records"]:
        timeline = record["timeline"]
        assert [event["phase"] for event in timeline] == required
        offsets = [event["monotonic_offset_s"] for event in timeline]
        assert offsets == sorted(offsets)
        assert all(right > left for left, right in zip(offsets, offsets[1:]))
        fsdp_start = timeline[3]["monotonic_offset_s"]
        fsdp_end = timeline[4]["monotonic_offset_s"]
        steps = record["step_timeline"]
        assert [step["step"] for step in steps] == [1, 2]
        assert all(fsdp_start <= step["start_offset_s"] < step["end_offset_s"] <= fsdp_end for step in steps)
        assert steps[0]["end_offset_s"] <= steps[1]["start_offset_s"]


def test_level2_negative_control_is_not_smoothed_into_success() -> None:
    failure = _load(ROOT / "artifacts/g09_level2_discard_failure.json")
    assert failure["status"] == "failed_as_expected_and_preserved"
    assert failure["before"]["combined_tp_sha256"] != failure["after"]["combined_tp_sha256"]
    assert len(set(failure["before"]["worker_sha256"])) == 2
    assert len(set(failure["after"]["worker_sha256"])) == 1
    assert failure["after"]["token_ids"] == [0] * 16
    assert failure["validation_failures"] == [
        "TP2 physical worker identity changed across sleep/train/wake",
        "deterministic probe text changed across lifecycle",
        "deterministic probe token ids changed across lifecycle",
    ]
