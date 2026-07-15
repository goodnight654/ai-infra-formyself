#!/usr/bin/env python3
"""Aggregate repeated KVForge NCCL JSON runs into a stability report."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


def summarize(paths: Iterable[Path]) -> dict[str, object]:
    paths = [Path(path) for path in paths]
    if not paths:
        raise ValueError("at least one NCCL run is required")
    groups: dict[tuple[str, int, str, int], list[dict[str, object]]] = defaultdict(list)
    run_metadata: list[dict[str, object]] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        run_metadata.append(
            {
                "path": str(path),
                "generated_at_utc": payload.get("generated_at_utc"),
                "environment": payload.get("environment"),
            }
        )
        for row in payload["results"]:
            key = (
                str(row["collective"]),
                int(row["numel_per_rank"]),
                str(row["dtype"]),
                int(row["world_size"]),
            )
            groups[key].append(row)

    rows: list[dict[str, object]] = []
    for key, samples in sorted(groups.items()):
        collective, numel, dtype, world_size = key
        latencies = [float(sample["avg_ms_slowest_rank"]) for sample in samples]
        bandwidths = [float(sample["bus_bandwidth_gbps"]) for sample in samples]
        rows.append(
            {
                "collective": collective,
                "numel_per_rank": numel,
                "dtype": dtype,
                "world_size": world_size,
                "successful_runs": len(samples),
                "avg_ms_mean": statistics.fmean(latencies),
                "avg_ms_stdev": statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
                "avg_ms_min": min(latencies),
                "avg_ms_max": max(latencies),
                "bus_bandwidth_gbps_mean": statistics.fmean(bandwidths),
                "bus_bandwidth_gbps_stdev": (
                    statistics.stdev(bandwidths) if len(bandwidths) > 1 else 0.0
                ),
                "bus_bandwidth_gbps_min": min(bandwidths),
                "bus_bandwidth_gbps_max": max(bandwidths),
            }
        )

    expected_per_group = len(paths)
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_count": len(paths),
        "all_groups_complete": all(
            int(row["successful_runs"]) == expected_per_group for row in rows
        ),
        "runs": run_metadata,
        "results": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/nccl_stability_summary.json"),
    )
    args = parser.parse_args()
    payload = summarize(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output}; complete={payload['all_groups_complete']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

