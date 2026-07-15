#!/usr/bin/env python3
"""Record current and capacity-boundary automatic placement decisions."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvforge.runtime.placement import AutoPlacementProfile, recommend_placement


def _git_commit(root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hardware-manifest",
        type=Path,
        default=Path("artifacts/hardware_manifest.json"),
    )
    parser.add_argument(
        "--model-manifest",
        type=Path,
        default=Path("artifacts/model_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/g01_auto_placement_matrix.json"),
    )
    args = parser.parse_args()
    root = ROOT
    hardware = args.hardware_manifest if args.hardware_manifest.is_absolute() else root / args.hardware_manifest
    model = args.model_manifest if args.model_manifest.is_absolute() else root / args.model_manifest
    output = args.output if args.output.is_absolute() else root / args.output
    current = AutoPlacementProfile.from_artifacts(
        hardware,
        model,
        input_tokens=128,
        output_tokens=64,
        concurrency=32,
        objective="throughput",
        gpu_memory_utilization=0.25,
    )
    scenarios = [
        {
            "name": "current_qwen_0_5b_throughput",
            "scope": "real current manifests",
            "profile": current,
        },
        {
            "name": "current_qwen_0_5b_latency",
            "scope": "real current manifests",
            "profile": replace(current, concurrency=1, objective="latency"),
        },
        {
            "name": "synthetic_single_gpu_capacity_boundary",
            "scope": "counterfactual weight size; logic coverage only, not a model benchmark",
            "profile": replace(
                current,
                model_weight_bytes=110 * 1024**3,
                concurrency=1,
                objective="capacity",
                gpu_memory_utilization=0.90,
            ),
        },
    ]
    rows = []
    for scenario in scenarios:
        profile = scenario["profile"]
        rows.append(
            {
                "name": scenario["name"],
                "scope": scenario["scope"],
                "inputs": {
                    key: value
                    for key, value in profile.__dict__.items()
                },
                "decision": recommend_placement(profile).to_dict(),
            }
        )
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_commit": _git_commit(root.parent),
        "hardware_manifest": str(hardware),
        "model_manifest": str(model),
        "scenarios": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
