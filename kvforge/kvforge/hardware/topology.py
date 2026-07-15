"""Reproducible, failure-preserving hardware and environment inventory."""

from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence


PACKAGE_PROBE = r"""
import importlib.metadata
import json
import platform
import sys

packages = {}
for name in ("torch", "vllm", "transformers", "trl", "safetensors", "flash_attn"):
    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        packages[name] = None

cuda = {}
try:
    import torch
    cuda = {
        "is_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "nccl": ".".join(str(value) for value in torch.cuda.nccl.version()),
    }
except Exception as exc:
    cuda = {"probe_error": f"{type(exc).__name__}: {exc}"}

print(json.dumps({
    "executable": sys.executable,
    "python": platform.python_version(),
    "packages": packages,
    "cuda": cuda,
}))
""".strip()


@dataclass(frozen=True)
class CommandResult:
    command: list[str]
    returncode: int | None
    stdout: str
    stderr: str
    status: str


def run_command(command: Sequence[str], timeout_sec: float = 15.0) -> CommandResult:
    """Run a command without a login shell and preserve all failure details."""

    command = [str(part) for part in command]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except FileNotFoundError as exc:
        return CommandResult(command, None, "", str(exc), "not_found")
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return CommandResult(command, None, stdout, stderr, "timeout")

    return CommandResult(
        command=command,
        returncode=completed.returncode,
        stdout=completed.stdout.strip(),
        stderr=completed.stderr.strip(),
        status="ok" if completed.returncode == 0 else "error",
    )


def _probe_python(python: Path, timeout_sec: float) -> dict[str, object]:
    result = run_command([str(python), "-c", PACKAGE_PROBE], timeout_sec=timeout_sec)
    payload: dict[str, object] = {"command_result": asdict(result)}
    if result.status == "ok":
        try:
            payload["environment"] = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            payload["parse_error"] = str(exc)
    return payload


def _git_state(timeout_sec: float) -> dict[str, object]:
    commands = {
        "commit": ["git", "rev-parse", "HEAD"],
        "branch": ["git", "branch", "--show-current"],
        "status": ["git", "status", "--short"],
    }
    results = {name: run_command(command, timeout_sec) for name, command in commands.items()}
    return {
        "commit": results["commit"].stdout or None,
        "branch": results["branch"].stdout or None,
        "dirty": bool(results["status"].stdout),
        "raw": {name: asdict(result) for name, result in results.items()},
    }


def collect_hardware_profile(
    output_dir: Path,
    extra_python: Iterable[Path] = (),
    timeout_sec: float = 15.0,
) -> dict[str, object]:
    """Collect M0 hardware artifacts and return the full manifest.

    A failed or unavailable probe is recorded with its status instead of being
    silently omitted. This is important for P2P and NUMA tooling, which may be
    absent or unsupported on otherwise usable systems.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    commands: dict[str, list[str]] = {
        "hostname": ["hostname"],
        "uname": ["uname", "-a"],
        "os_release": ["cat", "/etc/os-release"],
        "cpu": ["lscpu", "--json"],
        "memory": ["free", "--bytes"],
        "numa": ["numactl", "--hardware"],
        "gpu_list": ["nvidia-smi", "-L"],
        "gpu_topology": ["nvidia-smi", "topo", "-m"],
        "gpu_p2p_read": ["nvidia-smi", "topo", "-p2p", "r"],
        "gpu_p2p_write": ["nvidia-smi", "topo", "-p2p", "w"],
        "gpu_p2p_pci": ["nvidia-smi", "topo", "-p2p", "p"],
        "gpu_p2p_nvl": ["nvidia-smi", "topo", "-p2p", "n"],
        "gpu_query": [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,pci.bus_id,memory.total,driver_version,pstate,power.draw,power.limit,temperature.gpu,clocks.sm,clocks.mem,compute_cap",
            "--format=csv,noheader,nounits",
        ],
    }
    command_results = {
        name: run_command(command, timeout_sec=timeout_sec) for name, command in commands.items()
    }

    interpreters = [Path(sys.executable), *(Path(path) for path in extra_python)]
    unique_interpreters: list[Path] = []
    for interpreter in interpreters:
        expanded = interpreter.expanduser()
        absolute = expanded if expanded.is_absolute() else Path.cwd() / expanded
        absolute = absolute.absolute()
        # Do not resolve venv symlinks here. Two virtual environments can point
        # to the same base Python binary while exposing different sys.prefix
        # values and installed packages.
        if absolute not in unique_interpreters:
            unique_interpreters.append(absolute)

    environments = [
        _probe_python(interpreter, timeout_sec=timeout_sec)
        for interpreter in unique_interpreters
    ]

    gpu_lines = command_results["gpu_list"].stdout.splitlines()
    gpu_count = len([line for line in gpu_lines if line.strip().startswith("GPU ")])
    summary = {
        "generated_at_utc": generated_at,
        "hostname": command_results["hostname"].stdout or platform.node(),
        "gpu_count": gpu_count,
        "gpu_list_status": command_results["gpu_list"].status,
        "topology_status": command_results["gpu_topology"].status,
        "python_environment_count": len(environments),
    }
    manifest: dict[str, object] = {
        "schema_version": 1,
        "summary": summary,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "git": _git_state(timeout_sec),
        "environment_variables": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "NCCL_P2P_DISABLE",
                "NCCL_DEBUG",
                "PYTORCH_CUDA_ALLOC_CONF",
            )
        },
        "commands": {name: asdict(result) for name, result in command_results.items()},
        "python_environments": environments,
    }

    manifest_path = output_dir / "hardware_manifest.json"
    lock_path = output_dir / "environment.lock"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    environment_lock = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "git": manifest["git"],
        "python_environments": environments,
        "probe_commands": {
            name: shlex.join(command) for name, command in commands.items()
        },
    }
    lock_path.write_text(
        json.dumps(environment_lock, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest
