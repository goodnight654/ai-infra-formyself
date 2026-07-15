from __future__ import annotations

import json
from pathlib import Path

from kvforge.kv.budget import KVBudgetEstimator


def test_budget_calibrates_against_vllm_profile(tmp_path: Path) -> None:
    manifest = tmp_path / "model.json"
    manifest.write_text(
        json.dumps(
            {
                "structure": {
                    "num_hidden_layers": 24,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                }
            }
        ),
        encoding="utf-8",
    )
    estimator = KVBudgetEstimator.from_model_manifest(manifest)
    estimate = estimator.estimate(
        available_memory_bytes=24 * 1024**3,
        input_tokens=2048,
        output_tokens=32,
        safety_factor=0.9,
        profile_text=(
            "Available KV cache memory: 22.36 GiB\n"
            "GPU KV cache size: 1,953,856 tokens\n"
        ),
    )
    assert estimate.bytes_per_token == 12288
    assert estimate.profiled_token_capacity == 1_953_856
    assert estimate.profiled_kv_memory_bytes == int(22.36 * 1024**3)
    assert estimate.effective_token_capacity == int(1_953_856 * 0.9)
    assert estimate.max_concurrency == estimate.effective_token_capacity // 2080


def test_tp_budget_uses_sharded_kv_bytes() -> None:
    estimator = KVBudgetEstimator(
        num_layers=24,
        num_kv_heads=2,
        head_dim=64,
        tensor_parallel_size=2,
    )
    assert estimator.bytes_per_token == 6144
