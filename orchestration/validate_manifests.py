#!/usr/bin/env python3
"""Static policy checks for the Kubernetes learning manifests.

This catches repository policy mistakes without a cluster. It is intentionally
not a Kubernetes OpenAPI validation substitute; use kubectl server-side dry-run
or kubeconform against the target cluster version for that final gate.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import yaml


WORKLOAD_KINDS = {"Deployment", "StatefulSet", "DaemonSet", "Job", "CronJob", "Pod"}


@dataclass
class Finding:
    severity: str
    path: str
    resource: str
    message: str


def documents(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    for index, document in enumerate(yaml.safe_load_all(path.read_text(encoding="utf-8")), 1):
        if isinstance(document, dict):
            yield index, document


def pod_spec(document: dict[str, Any]) -> dict[str, Any] | None:
    kind = document.get("kind")
    spec = document.get("spec", {})
    if kind == "Pod":
        return spec
    if kind == "CronJob":
        return spec.get("jobTemplate", {}).get("spec", {}).get("template", {}).get("spec")
    if kind in {"Deployment", "StatefulSet", "DaemonSet", "Job"}:
        return spec.get("template", {}).get("spec")
    return None


def validate_document(document: dict[str, Any], path: Path) -> list[Finding]:
    findings: list[Finding] = []
    kind = str(document.get("kind", "unknown"))
    name = str(document.get("metadata", {}).get("name", "unnamed"))
    identity = f"{kind}/{name}"
    spec = pod_spec(document)
    if kind in WORKLOAD_KINDS and not spec:
        findings.append(Finding("error", str(path), identity, "missing pod template spec"))
        return findings
    if spec:
        containers = list(spec.get("initContainers", [])) + list(spec.get("containers", []))
        if not containers:
            findings.append(Finding("error", str(path), identity, "pod has no containers"))
        for container in containers:
            cname = container.get("name", "unnamed")
            image = str(container.get("image", ""))
            if not image:
                findings.append(Finding("error", str(path), identity, f"{cname}: image missing"))
            elif image.endswith(":latest") or ":" not in image.rsplit("/", 1)[-1]:
                findings.append(Finding("error", str(path), identity, f"{cname}: image is not version-pinned"))
            resources = container.get("resources", {})
            requests = resources.get("requests", {})
            limits = resources.get("limits", {})
            for required in ("cpu", "memory"):
                if required not in requests or required not in limits:
                    findings.append(
                        Finding("error", str(path), identity, f"{cname}: {required} request/limit required")
                    )
            for key, value in requests.items():
                if key.startswith("nvidia.com/") and limits.get(key) != value:
                    findings.append(
                        Finding("error", str(path), identity, f"{cname}: GPU request and limit must match")
                    )
    if kind == "PersistentVolumeClaim":
        spec = document.get("spec", {})
        if not spec.get("storageClassName"):
            findings.append(Finding("error", str(path), identity, "storageClassName must be explicit"))
        if "ReadWriteMany" not in spec.get("accessModes", []):
            findings.append(Finding("warning", str(path), identity, "PVC is not shared ReadWriteMany"))
    return findings


def validate_tree(root: Path) -> dict[str, Any]:
    findings: list[Finding] = []
    resources = 0
    kinds: dict[str, int] = {}
    for path in sorted(root.rglob("*.yaml")):
        for _, document in documents(path):
            resources += 1
            kind = str(document.get("kind", "unknown"))
            kinds[kind] = kinds.get(kind, 0) + 1
            findings.extend(validate_document(document, path))
    present = set(kinds)
    for required in {"ResourceQuota", "LimitRange", "PersistentVolumeClaim", "NetworkPolicy"} - present:
        findings.append(Finding("error", str(root), "tree", f"required resource kind missing: {required}"))
    return {
        "root": str(root),
        "resources": resources,
        "kinds": kinds,
        "errors": sum(item.severity == "error" for item in findings),
        "warnings": sum(item.severity == "warning" for item in findings),
        "findings": [asdict(item) for item in findings],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("orchestration/k8s"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate_tree(args.root)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    raise SystemExit(1 if result["errors"] else 0)


if __name__ == "__main__":
    main()
