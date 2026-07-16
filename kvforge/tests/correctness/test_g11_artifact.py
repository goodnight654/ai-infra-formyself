from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts/g11_lmcache_cpu_offload_matrix.json"


def test_g11_formal_artifact_and_raw_evidence_are_consistent() -> None:
    payload = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert payload["pass"] is True
    assert payload["validation_failures"] == []
    assert len(payload["records"]) == 6
    assert payload["implementation_commit"] == (
        "8f8fa0be2850ebf9bf3220c91266455aba1f8fff"
    )

    for record in payload["records"]:
        assert record["status"] == "ok"
        assert record["pass"] is True
        workload = record["workload"]
        prompt_len = int(workload["methodology"]["prompt_len"])
        working_set = int(workload["methodology"]["working_set_tokens"])
        assert working_set > int(record["gpu_kv_capacity_tokens"])
        assert len(workload["requests"]) == 22
        assert all(row["record"]["status"] == "ok" for row in workload["requests"])

        engine_log = ROOT / record["engine_log"]
        requests = engine_log.with_name("requests.jsonl")
        rss = ROOT / record["process_rss"]["artifact"]
        assert engine_log.is_file()
        assert requests.is_file()
        assert rss.is_file()
        assert len(requests.read_text(encoding="utf-8").splitlines()) == 22
        assert hashlib.sha256(engine_log.read_bytes()).hexdigest() == record[
            "engine_log_sha256"
        ]
        rss_rows = [
            json.loads(line) for line in rss.read_text(encoding="utf-8").splitlines()
        ]
        assert max(int(row["process_count"]) for row in rss_rows) >= 7

        revisit = workload["revisit"]
        external_hits = int(
            workload["metrics"]["revisit_delta"]["external_prefix_hits"]
        )
        if record["variant"] == "prefix_only":
            assert revisit["cached_prompt_tokens"] == 0
            assert external_hits == 0
            assert record["connector_active"] is False
        else:
            assert int(revisit["cached_prompt_tokens"]) >= int(prompt_len * 0.90)
            assert external_hits >= int(prompt_len * 0.90)
            assert record["connector_active"] is True
            assert record["cpu_backend_active"] is True
            assert record["unstable_hash_warning"] is False
            transfers = record["lmcache_transfer_summary"]
            assert int(transfers["store"]["transferred_tokens"]) >= working_set
            assert int(transfers["retrieve"]["transferred_tokens"]) >= int(
                prompt_len * 0.90
            )

    processed = ROOT / "benchmarks/processed/g11_lmcache_cpu_offload_matrix.json"
    assert ARTIFACT.read_bytes() == processed.read_bytes()
    assert (ROOT / "artifacts/g11_process_group_rss_failure_analysis.json").is_file()
