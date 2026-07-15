#!/usr/bin/env python3
"""Explainable multi-resource scheduler simulator for AI workloads.

This is a learning model of kube-scheduler's queue -> filter -> score -> reserve
path. It does not replace kube-scheduler and it deliberately makes storage and
network capacity explicit so their trade-offs can be exercised without a live
CSI/CNI/device-plugin stack.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


RESOURCE_KEYS = ("cpu_m", "memory_mib", "gpu_units", "ephemeral_gib", "network_gbps")
DEFAULT_WEIGHTS = {
    "resource_fit": 0.35,
    "balance": 0.15,
    "image_locality": 0.15,
    "topology_spread": 0.15,
    "gpu_conservation": 0.10,
    "network_headroom": 0.10,
}


def _resource_map(raw: dict[str, Any] | None) -> dict[str, float]:
    source = raw or {}
    result = {key: float(source.get(key, 0)) for key in RESOURCE_KEYS}
    if any(value < 0 for value in result.values()):
        raise ValueError("resource quantities must be non-negative")
    return result


@dataclass
class Node:
    name: str
    allocatable: dict[str, float]
    used: dict[str, float]
    labels: dict[str, str] = field(default_factory=dict)
    storage_classes: set[str] = field(default_factory=set)
    cached_images: set[str] = field(default_factory=set)
    running_groups: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Node":
        return cls(
            name=str(raw["name"]),
            allocatable=_resource_map(raw.get("allocatable")),
            used=_resource_map(raw.get("used")),
            labels={str(k): str(v) for k, v in raw.get("labels", {}).items()},
            storage_classes={str(item) for item in raw.get("storage_classes", [])},
            cached_images={str(item) for item in raw.get("cached_images", [])},
            running_groups={str(k): int(v) for k, v in raw.get("running_groups", {}).items()},
        )

    def available(self, resource: str) -> float:
        return self.allocatable[resource] - self.used[resource]

    def utilization_after(self, resource: str, request: float) -> float:
        capacity = self.allocatable[resource]
        return (self.used[resource] + request) / capacity if capacity else 0.0


@dataclass
class Workload:
    name: str
    priority: int
    resources: dict[str, float]
    image: str
    strategy: str = "balanced"
    group: str = "default"
    required_labels: dict[str, str] = field(default_factory=dict)
    storage_class: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Workload":
        strategy = str(raw.get("strategy", "balanced"))
        if strategy not in {"balanced", "binpack", "spread"}:
            raise ValueError(f"unsupported strategy: {strategy}")
        return cls(
            name=str(raw["name"]),
            priority=int(raw.get("priority", 0)),
            resources=_resource_map(raw.get("resources")),
            image=str(raw["image"]),
            strategy=strategy,
            group=str(raw.get("group", raw["name"])),
            required_labels={str(k): str(v) for k, v in raw.get("required_labels", {}).items()},
            storage_class=str(raw["storage_class"]) if raw.get("storage_class") else None,
        )


def filter_node(node: Node, workload: Workload) -> list[str]:
    """Return hard-constraint rejection reasons; an empty list is feasible."""
    reasons: list[str] = []
    for key, request in workload.resources.items():
        if request > node.available(key) + 1e-9:
            reasons.append(
                f"insufficient {key}: requested={request:g}, available={node.available(key):g}"
            )
    for key, expected in workload.required_labels.items():
        actual = node.labels.get(key)
        if actual != expected:
            reasons.append(f"label mismatch {key}: required={expected}, actual={actual}")
    if workload.storage_class and workload.storage_class not in node.storage_classes:
        reasons.append(f"storage class unavailable: {workload.storage_class}")
    return reasons


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _balance(values: list[float]) -> float:
    if len(values) < 2:
        return 1.0
    mean = _mean(values)
    variance = _mean([(value - mean) ** 2 for value in values])
    return max(0.0, 1.0 - math.sqrt(variance))


def score_node(
    node: Node,
    workload: Workload,
    *,
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Score a feasible node from 0 to 100 and return normalized components."""
    weights = weights or DEFAULT_WEIGHTS
    active = [
        key
        for key in RESOURCE_KEYS
        if workload.resources[key] > 0 and node.allocatable[key] > 0
    ]
    utilizations = [node.utilization_after(key, workload.resources[key]) for key in active]
    mean_utilization = _mean(utilizations)
    if workload.strategy == "binpack":
        resource_fit = mean_utilization
    elif workload.strategy == "spread":
        resource_fit = 1.0 - mean_utilization
    else:
        # Balanced placement rewards enough headroom without scattering every pod.
        resource_fit = 1.0 - abs(0.65 - mean_utilization)

    same_group = node.running_groups.get(workload.group, 0)
    topology_spread = 1.0 / (1.0 + same_group)
    has_gpu = node.allocatable["gpu_units"] > 0
    needs_gpu = workload.resources["gpu_units"] > 0
    gpu_conservation = 1.0 if needs_gpu == has_gpu or (needs_gpu and has_gpu) else 0.0
    network_capacity = node.allocatable["network_gbps"]
    network_after = node.available("network_gbps") - workload.resources["network_gbps"]
    network_headroom = max(0.0, network_after / network_capacity) if network_capacity else 0.0

    components = {
        "resource_fit": max(0.0, min(1.0, resource_fit)),
        "balance": _balance(utilizations),
        "image_locality": 1.0 if workload.image in node.cached_images else 0.0,
        "topology_spread": topology_spread,
        "gpu_conservation": gpu_conservation,
        "network_headroom": network_headroom,
    }
    denominator = sum(weights.values())
    total = sum(components[name] * weights[name] for name in weights) / denominator
    return round(total * 100, 6), {name: round(value, 6) for name, value in components.items()}


def reserve(node: Node, workload: Workload) -> None:
    for key, request in workload.resources.items():
        node.used[key] += request
    node.running_groups[workload.group] = node.running_groups.get(workload.group, 0) + 1
    node.cached_images.add(workload.image)


def schedule_one(nodes: list[Node], workload: Workload) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    feasible: list[tuple[float, str, Node]] = []
    for node in sorted(nodes, key=lambda item: item.name):
        reasons = filter_node(node, workload)
        if reasons:
            candidates.append({"node": node.name, "feasible": False, "reasons": reasons})
            continue
        score, components = score_node(node, workload)
        candidates.append(
            {
                "node": node.name,
                "feasible": True,
                "score": score,
                "score_components": components,
            }
        )
        feasible.append((score, node.name, node))

    decision: dict[str, Any] = {
        "workload": workload.name,
        "priority": workload.priority,
        "status": "unschedulable",
        "chosen_node": None,
        "candidates": candidates,
    }
    if feasible:
        _, _, chosen = max(feasible, key=lambda item: (item[0], item[1]))
        reserve(chosen, workload)
        decision.update(
            {
                "status": "scheduled",
                "chosen_node": chosen.name,
                "reserved": dict(workload.resources),
            }
        )
    return decision


def schedule_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    nodes = [Node.from_dict(raw) for raw in copy.deepcopy(scenario["nodes"])]
    workloads = [Workload.from_dict(raw) for raw in scenario["workloads"]]
    # QueueSort: higher priority first, then deterministic input name.
    workloads.sort(key=lambda item: (-item.priority, item.name))
    decisions = [schedule_one(nodes, workload) for workload in workloads]
    return {
        "scenario": scenario.get("name", "unnamed"),
        "algorithm": "priority -> filter -> score -> reserve",
        "decisions": decisions,
        "final_nodes": [
            {
                "name": node.name,
                "used": node.used,
                "remaining": {key: node.available(key) for key in RESOURCE_KEYS},
                "running_groups": node.running_groups,
            }
            for node in sorted(nodes, key=lambda item: item.name)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scenario = json.loads(args.scenario.read_text(encoding="utf-8"))
    result = schedule_scenario(scenario)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    scheduled = sum(item["status"] == "scheduled" for item in result["decisions"])
    print(f"scheduled={scheduled}/{len(result['decisions'])} output={args.output}")


if __name__ == "__main__":
    main()
