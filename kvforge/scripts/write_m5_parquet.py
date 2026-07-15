#!/usr/bin/env python3
"""Write the final normalized summary rows to the required Parquet artifact."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    source = root / "benchmarks/processed/m5_consolidated_rows.json"
    output = root / "benchmarks/results.parquet"
    rows = json.loads(source.read_text(encoding="utf-8"))
    required = {"E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "M3", "W5"}
    found = {row["experiment_id"] for row in rows}
    if not required <= found:
        raise AssertionError(f"missing experiment rows: {sorted(required - found)}")
    table = pa.Table.from_pylist(rows)
    metadata = dict(table.schema.metadata or {})
    metadata.update(
        {
            b"kvforge_schema_version": b"1",
            b"formal_m5_implementation_commit": b"308c0d4d32a907bc33c3efdfbbe4f5d60469b39e",
            b"row_semantics": b"one normalized experiment run or lifecycle measurement",
        }
    )
    table = table.replace_schema_metadata(metadata)
    pq.write_table(table, output, compression="zstd")
    print(output, table.num_rows, table.num_columns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
