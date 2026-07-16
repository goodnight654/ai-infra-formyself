from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts/g13_lora_sync_matrix.json"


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


def test_g13_formal_matrix_is_bound_to_clean_implementation(result: dict) -> None:
    assert result["schema_version"] == 1
    assert result["goal"] == "G13 LoRA Adapter Sync vs Full Weight Sync"
    assert result["status"] == "completed"
    assert result["pass"] is True
    assert result["git"] == {
        "commit": "f53a20a24ae634ac1a96e0932068a2470e27e91b",
        "status_before_run": "",
        "clean_required": True,
    }
    assert result["config"]["experiment"]["repeats"] == 3
    assert result["config"]["experiment"]["max_aligned_logprob_delta"] == 0.12
    assert result["config"]["experiment"]["max_mean_aligned_logprob_delta"] == 0.035
    assert result["raw_root"].endswith("benchmarks/raw/g13_lora_sync/f53a20a24ae6")


def test_g13_has_six_fresh_successful_worker_records(result: dict) -> None:
    records = result["records"]
    assert len(records) == 6
    assert {(row["variant"], row["repeat"]) for row in records} == {
        (variant, repeat)
        for variant in ("adapter", "full")
        for repeat in (1, 2, 3)
    }
    assert len(result["worker_runs"]) == 6
    assert all(row["returncode"] == 0 for row in result["worker_runs"])
    assert all(row["status"] == "ok" and row["pass"] for row in records)
    assert all(row["validation_failures"] == [] for row in records)
    assert all(row["git_commit"] == result["git"]["commit"] for row in records)

    for row in records:
        raw_record = Path(row["record_path"])
        engine_log = Path(row["engine_log"])
        assert raw_record.is_file()
        assert engine_log.is_file()
        assert _sha256(engine_log) == row["engine_log_sha256"]
        raw = _load(raw_record)
        assert raw["variant"] == row["variant"]
        assert raw["repeat"] == row["repeat"]
        assert raw["receiver_hash"] == row["receiver_hash"]
        text = engine_log.read_text(encoding="utf-8")
        assert "OutOfMemoryError" not in text
        assert '"POST /collective_rpc HTTP/1.1" 200 OK' in text


def test_adapter_payload_hash_and_inplace_update_are_real(result: dict) -> None:
    rows = [row for row in result["records"] if row["variant"] == "adapter"]
    assert len(rows) == 3
    for row in rows:
        assert row["payload"] == {
            "logical_tensor_bytes": 2_162_688,
            "serialized_tensor_file_bytes": 2_175_136,
            "config_file_bytes": 483,
            "total_file_bytes": 2_175_619,
            "tensor_count": 96,
            "transport": "shared_filesystem_peft_directory",
        }
        assert row["initial_adapter_load"]["response"].startswith("Success:")
        assert row["load_response"].startswith("Success:")
        assert (
            row["initial_receiver_hash"]["sha256"]
            == row["expected_zero_adapter_hash"]["sha256"]
        )
        assert row["initial_receiver_hash"]["sha256"] != row["receiver_hash"]["sha256"]
        assert row["receiver_hash"]["sha256"] == row["expected_receiver_hash"]["sha256"]
        assert row["receiver_hash"]["parameter_tensors"] == 96
        assert row["receiver_hash"]["bytes"] == 1_081_344
        assert row["sync"]["initial_load_excluded"] is True
        assert row["sync"]["receiver_hash_excluded"] is True


def test_full_payload_and_physical_receiver_hash_match(result: dict) -> None:
    rows = [row for row in result["records"] if row["variant"] == "full"]
    assert len(rows) == 3
    for row in rows:
        assert row["payload"] == {
            "logical_tensor_bytes": 988_065_536,
            "serialized_tensor_file_bytes": None,
            "config_file_bytes": 0,
            "total_file_bytes": 988_065_536,
            "tensor_count": 290,
            "transport": "dense_checkpoint_format_nccl_broadcast",
        }
        assert (
            row["initial_receiver_hash"]["sha256"]
            == row["expected_initial_receiver_hash"]["sha256"]
        )
        assert row["initial_receiver_hash"]["sha256"] != row["receiver_hash"]["sha256"]
        assert row["receiver_hash"]["sha256"] == row["expected_receiver_hash"]["sha256"]
        assert row["receiver_hash"]["parameter_tensors"] == 170
        assert row["receiver_hash"]["bytes"] == 988_065_536
        assert row["sync"]["nccl_init_excluded"] is True
        assert row["sync"]["receiver_hash_excluded"] is True
        assert row["sync"]["largest_tensor_bytes"] == 272_269_312
        assert row["sync"]["effective_buffer_bytes"] == 272_269_312


def test_every_record_has_nonzero_exact_merge(result: dict) -> None:
    for row in result["records"]:
        audit = row["offline_merge"]
        assert audit["modules"] == 48
        assert audit["nonzero_update_modules"] == 48
        assert audit["max_abs_error"] == 0.0
        assert audit["all_exact_after_base_dtype_cast"] is True
        assert len(audit["rows"]) == 48
        assert all(item["update_l2"] > 0 for item in audit["rows"])
        assert all(item["exact_after_base_dtype_cast"] for item in audit["rows"])


def test_payload_timing_and_quality_gates_pass(result: dict) -> None:
    aggregate = result["aggregate"]
    assert aggregate["validation_failures"] == []
    assert aggregate["pass"] is True
    assert all(aggregate["gates"].values())
    adapter = aggregate["variants"]["adapter"]
    full = aggregate["variants"]["full"]
    assert adapter["median_logical_tensor_bytes"] == 2_162_688
    assert full["median_logical_tensor_bytes"] == 988_065_536
    assert full["median_logical_tensor_bytes"] / adapter["median_logical_tensor_bytes"] == pytest.approx(
        456.86919981060606
    )
    assert adapter["median_operational_total_s"] == pytest.approx(0.015132606960833073)
    assert full["median_operational_total_s"] == pytest.approx(0.06473756581544876)
    assert full["median_operational_total_s"] / adapter["median_operational_total_s"] == pytest.approx(
        4.278018056175356
    )

    assert len(aggregate["paired_quality"]) == 3
    for pair in aggregate["paired_quality"]:
        quality = pair["quality"]
        assert quality["prompts"] == 4
        assert quality["token_exact_match_rate"] == 1.0
        assert quality["text_exact_match_rate"] == 1.0
        assert quality["aligned_token_logprob_count"] == 32
        assert quality["mean_absolute_logprob_delta"] == pytest.approx(
            0.02753285544008577
        )
        assert quality["max_absolute_logprob_delta"] == pytest.approx(
            0.0984029769897461
        )


def test_failed_attempts_remain_explicit_nonformal_evidence() -> None:
    oom = _load(ROOT / "artifacts/g13_full_attempt1_cotenant_oom.json")
    envelope = _load(
        ROOT / "artifacts/g13_attempt2_bf16_logprob_envelope_failure.json"
    )
    assert oom["status"] == "failed_preserved"
    assert oom["failure"]["type"] == "torch.OutOfMemoryError"
    assert oom["failure"]["requested_allocation_mib"] == 266.0
    assert Path(ROOT / oom["evidence"]["engine_log"]).is_file()
    assert envelope["status"] == "failed_preserved"
    assert envelope["matrix"]["token_exact_match_rate_each_repeat"] == 1.0
    assert envelope["matrix"]["declared_attempt2_max_tolerance"] == 0.02
    assert envelope["corrective_action"]["implementation_changed"] is False
