from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from summarize_nccl_runs import summarize


def _write_run(path: Path, latency: float, bandwidth: float) -> None:
    path.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-07-15T00:00:00Z",
                "environment": {"NCCL_P2P_DISABLE": "1"},
                "results": [
                    {
                        "collective": "all_reduce",
                        "numel_per_rank": 1024,
                        "dtype": "float32",
                        "world_size": 2,
                        "avg_ms_slowest_rank": latency,
                        "bus_bandwidth_gbps": bandwidth,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_repeated_runs_are_aggregated(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    _write_run(first, latency=2.0, bandwidth=10.0)
    _write_run(second, latency=4.0, bandwidth=20.0)
    result = summarize([first, second])
    assert result["all_groups_complete"] is True
    assert result["results"][0]["successful_runs"] == 2
    assert result["results"][0]["avg_ms_mean"] == 3.0
    assert result["results"][0]["bus_bandwidth_gbps_mean"] == 15.0

