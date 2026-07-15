"""Run a version-bound vLLM capability probe in its own Python environment."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def _implementation_commit(project_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def probe_model_capabilities(
    model_path: Path,
    *,
    runtime_python: Path,
    run_load_smoke: bool = False,
    timeout_sec: float = 300.0,
    max_model_len: int = 128,
    gpu_memory_utilization: float = 0.10,
) -> dict[str, Any]:
    """Probe vLLM format/architecture support and optionally load a real model.

    The probe must run under the exact interpreter that owns vLLM. The parent
    process stays dependency-light and records the child exit code and complete
    output so import, startup, OOM, and model errors cannot be hidden.
    """

    model_path = Path(model_path).expanduser().resolve()
    # Keep the venv launcher path intact. Resolving its symlink to the base
    # interpreter changes sys.prefix and silently drops the venv site-packages.
    runtime_python = Path(os.path.abspath(Path(runtime_python).expanduser()))
    if not model_path.is_dir():
        raise FileNotFoundError(f"model path is not a directory: {model_path}")
    if not runtime_python.is_file():
        raise FileNotFoundError(f"runtime Python does not exist: {runtime_python}")
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive")
    if max_model_len <= 0:
        raise ValueError("max_model_len must be positive")
    if not 0 < gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")

    project_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    # Invoking a venv interpreter by absolute path does not activate the venv;
    # runtime helpers such as ninja still need its bin directory on PATH.
    env["PATH"] = f"{runtime_python.parent}{os.pathsep}{env.get('PATH', '')}"
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{project_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(project_root)
    )
    with tempfile.TemporaryDirectory(prefix="kvforge-model-probe-") as temp_dir:
        child_output = Path(temp_dir) / "probe.json"
        command = [
            str(runtime_python),
            "-m",
            "kvforge.models.vllm_probe",
            "--model-path",
            str(model_path),
            "--output",
            str(child_output),
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            str(gpu_memory_utilization),
        ]
        if run_load_smoke:
            command.append("--run-load-smoke")
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=env,
            )
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            return {
                "schema_version": 1,
                "status": "timeout",
                "command": command,
                "timeout_sec": timeout_sec,
                "exit_code": None,
                "process_stdout": exc.stdout or "",
                "process_stderr": exc.stderr or "",
                "vllm_load_status": "timeout" if run_load_smoke else "not_run",
                "provenance": {
                    "implementation_commit": _implementation_commit(project_root),
                    "model_path": str(model_path),
                    "runtime_python": str(runtime_python),
                },
            }

        result: dict[str, Any]
        if child_output.is_file():
            result = json.loads(child_output.read_text(encoding="utf-8"))
        else:
            result = {
                "schema_version": 1,
                "status": "probe_process_failed",
                "vllm_load_status": "failed" if run_load_smoke else "not_run",
            }
        result["probe_process"] = {
            "command": command,
            "exit_code": completed.returncode,
            "timeout_sec": timeout_sec,
            "timed_out": timed_out,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
        if completed.returncode != 0 and result.get("status") == "ok":
            result["status"] = "probe_process_failed"
        result["provenance"] = {
            "implementation_commit": _implementation_commit(project_root),
            "model_path": str(model_path),
            "runtime_python": str(runtime_python),
        }
        return result
