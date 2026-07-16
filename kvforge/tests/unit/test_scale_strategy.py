from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvforge.models.scale_strategy import (
    build_nominal_scale_matrix,
    capacity_floor_assessment,
    discover_local_hf_snapshots,
    minimum_weight_bytes,
)


def test_minimum_weight_bytes_handles_packed_formats() -> None:
    assert minimum_weight_bytes(70_000_000_000, 16) == 140_000_000_000
    assert minimum_weight_bytes(70_000_000_000, 8) == 70_000_000_000
    assert minimum_weight_bytes(70_000_000_001, 4) == 35_000_000_001
    with pytest.raises(ValueError, match="parameter_count"):
        minimum_weight_bytes(0, 16)


def test_capacity_floor_only_proves_impossible_cases() -> None:
    memory = 101_971_722_240
    small = capacity_floor_assessment(
        parameter_count=40_000_000_000,
        bits_per_parameter=16,
        per_gpu_total_bytes=memory,
    )
    large = capacity_floor_assessment(
        parameter_count=60_000_000_000,
        bits_per_parameter=16,
        per_gpu_total_bytes=memory,
    )
    assert small["single"]["verdict"] == "not_disqualified_by_floor_runtime_measurement_required"
    assert large["single"]["verdict"] == "proven_not_fit_by_weight_floor"
    assert large["tp2"]["verdict"] == "not_disqualified_by_floor_runtime_measurement_required"
    assert "KV cache" in large["excluded_from_floor"]


def test_nominal_matrix_marks_every_unavailable_tier_blocked() -> None:
    rows = build_nominal_scale_matrix(
        per_gpu_total_bytes=101_971_722_240,
        gpu_count=2,
        discovered_repo_ids=("Qwen/Qwen2.5-0.5B-Instruct",),
        cache_roots=(Path("/cache/a"), Path("/cache/b")),
    )
    assert [row["tier_id"] for row in rows] == [
        "small_7b",
        "small_14b",
        "medium_20b",
        "medium_40b",
        "large_60b",
        "large_70b",
    ]
    assert all(row["runtime_status"] == "blocked_missing_checkpoint" for row in rows)
    assert rows[3]["bf16_single_boundary"].startswith("not_disqualified")
    assert rows[4]["bf16_single_boundary"] == "proven_not_fit_by_weight_floor"


def _write_minimal_safetensors(path: Path) -> None:
    header = json.dumps(
        {"weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}},
        separators=(",", ":"),
    ).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 8)


def test_local_inventory_distinguishes_complete_and_incomplete(tmp_path: Path) -> None:
    cache = tmp_path / "hub"
    complete = cache / "models--Example--Tiny" / "snapshots" / "abc"
    complete.mkdir(parents=True)
    (complete / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny",
                "architectures": ["TinyForCausalLM"],
                "torch_dtype": "bfloat16",
                "num_hidden_layers": 2,
                "hidden_size": 8,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "vocab_size": 32,
                "max_position_embeddings": 128,
            }
        )
    )
    _write_minimal_safetensors(complete / "model.safetensors")
    incomplete = cache / "models--Example--Missing" / "snapshots" / "def"
    incomplete.mkdir(parents=True)
    (incomplete / "config.json").write_text("{}")

    result = discover_local_hf_snapshots((cache, tmp_path / "absent"))
    by_repo = {record.get("repo_id"): record for record in result["records"] if record.get("repo_id")}
    assert by_repo["Example/Tiny"]["status"] == "complete_local_checkpoint"
    assert by_repo["Example/Tiny"]["parameter_count"] == 4
    assert by_repo["Example/Tiny"]["is_causal_lm"] is True
    assert by_repo["Example/Missing"]["status"] == "incomplete_snapshot"
    assert any(record["status"] == "missing_cache_root" for record in result["records"])
