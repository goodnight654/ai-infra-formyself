from orchestration.resource_scheduler import (
    Node,
    Workload,
    filter_node,
    schedule_scenario,
    score_node,
)


def node(name: str, *, gpu: float = 0, image: bool = False) -> Node:
    return Node.from_dict(
        {
            "name": name,
            "allocatable": {
                "cpu_m": 8000,
                "memory_mib": 32768,
                "gpu_units": gpu,
                "ephemeral_gib": 100,
                "network_gbps": 25,
            },
            "labels": {"accelerator": "gpu" if gpu else "none"},
            "storage_classes": ["shared-rwx"],
            "cached_images": ["example:v1"] if image else [],
        }
    )


def workload(**overrides: object) -> Workload:
    raw: dict[str, object] = {
        "name": "test",
        "priority": 1,
        "image": "example:v1",
        "resources": {"cpu_m": 1000, "memory_mib": 1024},
        "storage_class": "shared-rwx",
    }
    raw.update(overrides)
    return Workload.from_dict(raw)


def test_filter_reports_every_hard_constraint() -> None:
    candidate = node("cpu")
    request = workload(
        resources={"cpu_m": 9000, "memory_mib": 1024, "gpu_units": 1},
        required_labels={"accelerator": "gpu"},
        storage_class="fast-rwx",
    )
    reasons = filter_node(candidate, request)
    assert any("insufficient cpu_m" in reason for reason in reasons)
    assert any("insufficient gpu_units" in reason for reason in reasons)
    assert any("label mismatch" in reason for reason in reasons)
    assert any("storage class unavailable" in reason for reason in reasons)


def test_image_locality_is_soft_score_not_filter() -> None:
    cached = node("cached", image=True)
    uncached = node("uncached", image=False)
    request = workload()
    assert filter_node(uncached, request) == []
    assert score_node(cached, request)[0] > score_node(uncached, request)[0]


def test_cpu_workload_conserves_gpu_node() -> None:
    cpu = node("cpu", gpu=0)
    gpu = node("gpu", gpu=4)
    request = workload()
    assert score_node(cpu, request)[0] > score_node(gpu, request)[0]


def test_priority_queue_and_reservation_make_later_job_unschedulable() -> None:
    scenario = {
        "name": "priority",
        "nodes": [
            {
                "name": "gpu",
                "allocatable": {
                    "cpu_m": 8000,
                    "memory_mib": 32768,
                    "gpu_units": 2,
                    "ephemeral_gib": 100,
                    "network_gbps": 25,
                },
                "labels": {"accelerator": "gpu"},
                "storage_classes": ["shared-rwx"],
            }
        ],
        "workloads": [
            {
                "name": "low",
                "priority": 1,
                "image": "low:v1",
                "resources": {"gpu_units": 2},
            },
            {
                "name": "high",
                "priority": 100,
                "image": "high:v1",
                "resources": {"gpu_units": 2},
            },
        ],
    }
    result = schedule_scenario(scenario)
    assert [item["workload"] for item in result["decisions"]] == ["high", "low"]
    assert result["decisions"][0]["status"] == "scheduled"
    assert result["decisions"][1]["status"] == "unschedulable"
    assert "insufficient gpu_units" in result["decisions"][1]["candidates"][0]["reasons"][0]


def test_tie_break_is_deterministic() -> None:
    scenario = {
        "nodes": [
            {
                "name": name,
                "allocatable": {
                    "cpu_m": 8000,
                    "memory_mib": 32768,
                    "ephemeral_gib": 100,
                    "network_gbps": 25,
                },
            }
            for name in ["node-a", "node-b"]
        ],
        "workloads": [
            {"name": "work", "image": "work:v1", "resources": {"cpu_m": 1000}}
        ],
    }
    assert schedule_scenario(scenario)["decisions"][0]["chosen_node"] == "node-b"
