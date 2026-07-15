from pathlib import Path

import yaml

from orchestration.validate_manifests import validate_tree


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "orchestration" / "k8s"


def test_manifest_policy_gate() -> None:
    result = validate_tree(MANIFESTS)
    assert result["resources"] >= 10
    assert result["errors"] == 0, result["findings"]
    assert result["kinds"]["NetworkPolicy"] >= 2


def test_gpu_workloads_use_integer_matching_requests_and_limits() -> None:
    path = MANIFESTS / "workloads" / "inference.yaml"
    deployment = next(doc for doc in yaml.safe_load_all(path.read_text()) if doc.get("kind") == "Deployment")
    resources = deployment["spec"]["template"]["spec"]["containers"][0]["resources"]
    request = resources["requests"]["nvidia.com/gpu"]
    assert request == resources["limits"]["nvidia.com/gpu"] == "1"


def test_shared_storage_is_explicit_rwx() -> None:
    path = MANIFESTS / "storage" / "shared-cache-pvc.yaml"
    pvc = yaml.safe_load(path.read_text())
    assert pvc["spec"]["storageClassName"] == "shared-rwx"
    assert "ReadWriteMany" in pvc["spec"]["accessModes"]
