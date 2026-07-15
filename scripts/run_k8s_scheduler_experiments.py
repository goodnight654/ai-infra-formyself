#!/usr/bin/env python3
"""Compare scheduler placement strategies on the same mixed AI cluster."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestration.resource_scheduler import RESOURCE_KEYS, schedule_scenario


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def chosen_candidate(decision: dict[str, object]) -> dict[str, object] | None:
    chosen = decision["chosen_node"]
    return next(
        (item for item in decision["candidates"] if item["node"] == chosen),  # type: ignore[index]
        None,
    )


def experiment(base: dict[str, object], strategy: str) -> dict[str, object]:
    scenario = copy.deepcopy(base)
    for workload in scenario["workloads"]:  # type: ignore[index]
        workload["strategy"] = strategy
    result = schedule_scenario(scenario)
    scheduled = [item for item in result["decisions"] if item["status"] == "scheduled"]
    candidates = [chosen_candidate(item) for item in scheduled]
    candidates = [item for item in candidates if item]
    cpu_utilizations = [
        node["used"]["cpu_m"] / (node["used"]["cpu_m"] + node["remaining"]["cpu_m"])
        for node in result["final_nodes"]
    ]
    totals = {
        key: sum(node["used"][key] for node in result["final_nodes"])  # type: ignore[index]
        for key in RESOURCE_KEYS
    }
    capacities = {
        key: sum(
            node["used"][key] + node["remaining"][key]  # type: ignore[index]
            for node in result["final_nodes"]
        )
        for key in RESOURCE_KEYS
    }
    return {
        "strategy": strategy,
        "scheduled": len(scheduled),
        "unschedulable": len(result["decisions"]) - len(scheduled),
        "mean_chosen_score": sum(float(item["score"]) for item in candidates) / len(candidates),
        "image_locality_hits": sum(
            float(item["score_components"]["image_locality"]) for item in candidates  # type: ignore[index]
        ),
        "cpu_utilization": ratio(totals["cpu_m"], capacities["cpu_m"]),
        "memory_utilization": ratio(totals["memory_mib"], capacities["memory_mib"]),
        "gpu_utilization": ratio(totals["gpu_units"], capacities["gpu_units"]),
        "network_reserved_ratio": ratio(totals["network_gbps"], capacities["network_gbps"]),
        "placement_nodes": len({item["chosen_node"] for item in scheduled}),
        "max_node_cpu_utilization": max(cpu_utilizations),
        "node_cpu_utilization_stdev": statistics.pstdev(cpu_utilizations),
        "largest_remaining_cpu_m": max(node["remaining"]["cpu_m"] for node in result["final_nodes"]),
        "placements": ";".join(f"{item['workload']}={item['chosen_node']}" for item in scheduled),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        type=Path,
        default=Path("orchestration/scenarios/strategy_tradeoff.json"),
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/k8s_scheduler_strategies.csv"))
    args = parser.parse_args()
    base = json.loads(args.scenario.read_text(encoding="utf-8"))
    rows = [experiment(base, strategy) for strategy in ("balanced", "binpack", "spread")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} strategies to {args.output}")


if __name__ == "__main__":
    main()
