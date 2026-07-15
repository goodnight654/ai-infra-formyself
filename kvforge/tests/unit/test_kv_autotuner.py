from __future__ import annotations

import json
from pathlib import Path

from kvforge.kv.autotuner import (
    KVAutoTuneConstraints,
    KVAutoTuner,
    apply_candidate,
    build_candidate_grid,
)
from kvforge.runtime.config import load_runtime_config


def _candidates():
    return build_candidate_grid(
        gpu_memory_utilization=[0.25],
        max_num_seqs=[64, 128],
        max_num_batched_tokens=[4096],
        block_size=[16],
        kv_cache_dtype=["auto"],
        chunked_prefill=[True],
        prefix_caching=[True],
    )


def test_tuner_selects_best_goodput_that_satisfies_all_constraints(tmp_path: Path) -> None:
    candidates = _candidates()

    def evaluate(candidate):
        if candidate.max_num_seqs == 128:
            return {
                "status": "ok",
                "failed_requests": 0,
                "oom_count": 0,
                "p95_ttft_ms": 120.0,
                "p95_itl_ms": 5.0,
                "p95_e2e_ms": 900.0,
                "goodput_requests_per_s": 20.0,
                "total_tokens_per_s": 3000.0,
            }
        return {
            "status": "ok",
            "failed_requests": 0,
            "oom_count": 0,
            "p95_ttft_ms": 80.0,
            "p95_itl_ms": 5.0,
            "p95_e2e_ms": 900.0,
            "goodput_requests_per_s": 10.0,
            "total_tokens_per_s": 2000.0,
            "source_artifact": "run.json",
        }

    records = tmp_path / "records.jsonl"
    summary = tmp_path / "summary.json"
    result = KVAutoTuner(
        KVAutoTuneConstraints(100.0, 10.0, 1000.0),
        provenance={"git_commit": "abc"},
    ).search(candidates, evaluate, records_jsonl=records, summary_json=summary)
    assert result.selected is not None
    assert result.selected["candidate"]["max_num_seqs"] == 64
    assert len(records.read_text().splitlines()) == 2
    assert json.loads(summary.read_text())["feasible_count"] == 1


def test_tuner_preserves_oom_and_exception_evidence() -> None:
    candidates = _candidates()

    def evaluate(candidate):
        if candidate.max_num_seqs == 64:
            raise RuntimeError("CUDA out of memory while profiling")
        raise ValueError("bad engine flag")

    result = KVAutoTuner(KVAutoTuneConstraints(100.0, 10.0, 1000.0)).search(
        candidates,
        evaluate,
    )
    assert result.selected is None
    assert result.records[0]["status"] == "oom"
    assert result.records[0]["oom_count"] == 1
    assert "RuntimeError" in result.records[0]["error"]
    assert result.records[1]["status"] == "error"


def test_candidate_grid_deduplicates_axes() -> None:
    candidates = build_candidate_grid(
        gpu_memory_utilization=[0.25, 0.25],
        max_num_seqs=[64],
        max_num_batched_tokens=[4096],
        block_size=[16],
        kv_cache_dtype=["auto"],
        chunked_prefill=[True],
        prefix_caching=[True],
    )
    assert len(candidates) == 1


def test_candidate_can_be_applied_to_runtime_config(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    vllm = tmp_path / "vllm"
    vllm.write_text("", encoding="utf-8")
    config_path = tmp_path / "serve.yaml"
    config_path.write_text(
        """
name: base
model:
  path: model
  served_name: test
serve:
  parallel_mode: single
  port: 8100
  cuda_devices: [0]
  vllm_bin: vllm
""",
        encoding="utf-8",
    )
    tuned = apply_candidate(load_runtime_config(config_path), _candidates()[0])
    assert tuned.serve.max_num_seqs == 64
    assert tuned.serve.max_num_batched_tokens == 4096
    assert tuned.serve.block_size == 16
    assert tuned.serve.enable_prefix_caching
