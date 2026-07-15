import json
from pathlib import Path

from scripts.run_k8s_scheduler_experiments import experiment


ROOT = Path(__file__).resolve().parents[1]


def test_experiment_reports_all_resource_dimensions() -> None:
    scenario = json.loads(
        (ROOT / "orchestration" / "scenarios" / "strategy_tradeoff.json").read_text()
    )
    row = experiment(scenario, "balanced")
    assert row["scheduled"] == 3
    assert row["unschedulable"] == 0
    for key in ("cpu_utilization", "memory_utilization", "gpu_utilization", "network_reserved_ratio"):
        assert 0 <= row[key] <= 1
    assert "worker-1=" in row["placements"]


def test_binpack_and_spread_produce_different_placements() -> None:
    scenario = json.loads(
        (ROOT / "orchestration" / "scenarios" / "strategy_tradeoff.json").read_text()
    )
    packed = experiment(scenario, "binpack")
    spread = experiment(scenario, "spread")
    assert packed["placements"] != spread["placements"]
    assert packed["max_node_cpu_utilization"] > spread["max_node_cpu_utilization"]
