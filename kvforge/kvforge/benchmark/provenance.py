"""Reproducibility metadata and repeated-run statistics for formal matrices."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


FORMAL_PACKAGES = (
    "aiohttp",
    "numpy",
    "pandas",
    "pyarrow",
    "pynvml",
    "safetensors",
    "torch",
    "transformers",
    "vllm",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def capture_experiment_provenance(
    root: Path,
    *,
    config_paths: Iterable[Path] = (),
    data_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    root = Path(root).resolve()
    status = _git(root, "status", "--porcelain")
    container_detected = Path("/.dockerenv").exists()
    cgroup = Path("/proc/1/cgroup")
    if cgroup.is_file():
        cgroup_text = cgroup.read_text(encoding="utf-8", errors="replace")
        container_detected = container_detected or any(
            marker in cgroup_text for marker in ("docker", "containerd", "kubepods")
        )
    image = (
        os.environ.get("KVFORGE_DOCKER_IMAGE")
        or os.environ.get("CONTAINER_IMAGE")
        or None
    )
    files = []
    for kind, paths in (("config", config_paths), ("data", data_paths)):
        for raw_path in paths:
            path = Path(raw_path)
            path = path if path.is_absolute() else root / path
            if not path.is_file():
                raise FileNotFoundError(path)
            files.append(
                {
                    "kind": kind,
                    "path": str(path.relative_to(root)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    packages = {}
    for package in FORMAL_PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    lock = root / "artifacts/environment.lock"
    vllm_python = root.parent / ".venv-vllm/bin/python"
    vllm_runtime: dict[str, Any] | None = None
    if vllm_python.is_file():
        probe = subprocess.run(
            [
                str(vllm_python),
                "-c",
                (
                    "import importlib.metadata as m,json,sys;"
                    "names=['vllm','torch','transformers','aiohttp','pynvml'];"
                    "print(json.dumps({'python':sys.version,'packages':"
                    "{n:(m.version(n) if any(d.metadata['Name'].lower()==n for d in m.distributions()) else None) for n in names}}))"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
            env={key: value for key, value in os.environ.items() if key != "LD_LIBRARY_PATH"},
        )
        vllm_runtime = json.loads(probe.stdout)
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": {
            "commit": _git(root, "rev-parse", "HEAD"),
            "branch": _git(root, "branch", "--show-current"),
            "dirty": bool(status),
            "status_porcelain": status.splitlines(),
        },
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "dependencies": packages,
        "vllm_runtime": vllm_runtime,
        "cuda_runtime": getattr(__import__("torch").version, "cuda", None),
        "container": {
            "detected": container_detected,
            "docker_image": image,
            "recorded_value": image or "NONE_BARE_METAL_HOST",
            "semantics": (
                "explicit image identifier"
                if image
                else "no container runtime/image detected; bare-metal run recorded explicitly"
            ),
        },
        "environment_lock": (
            {
                "path": str(lock.relative_to(root)),
                "sha256": sha256_file(lock),
            }
            if lock.is_file()
            else None
        ),
        "inputs": files,
    }


def repeated_statistics(values: Iterable[float]) -> dict[str, float | int | None]:
    materialized = [float(value) for value in values]
    if not materialized:
        return {
            "n": 0,
            "mean": None,
            "std_population": None,
            "ci95_half_width": None,
            "min": None,
            "max": None,
        }
    std = statistics.pstdev(materialized)
    return {
        "n": len(materialized),
        "mean": statistics.fmean(materialized),
        "std_population": std,
        "ci95_half_width": 1.96 * std / len(materialized) ** 0.5,
        "min": min(materialized),
        "max": max(materialized),
    }
