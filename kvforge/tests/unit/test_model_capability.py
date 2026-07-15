from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from kvforge.models.capability import probe_model_capabilities


def test_probe_uses_requested_runtime_and_preserves_process_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    runtime_python = tmp_path / "python"
    runtime_python.write_text("", encoding="utf-8")

    captured_env: dict[str, str] = {}

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[0] == "git":
            return subprocess.CompletedProcess(command, 0, "test-commit\n", "")
        captured_env.update(kwargs["env"])  # type: ignore[arg-type]
        output = Path(command[command.index("--output") + 1])
        output.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "ok",
                    "formats": {"fp8": {"runtime_format_supported": True}},
                    "vllm_load_status": "not_run",
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, "runtime stdout", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = probe_model_capabilities(
        model_path,
        runtime_python=runtime_python,
        run_load_smoke=False,
    )
    command = result["probe_process"]["command"]
    assert command[0] == str(runtime_python.absolute())
    assert "--run-load-smoke" not in command
    assert result["formats"]["fp8"]["runtime_format_supported"]
    assert result["probe_process"]["stdout"] == "runtime stdout"
    assert "implementation_commit" in result["provenance"]
    assert captured_env["PATH"].split(":", maxsplit=1)[0] == str(tmp_path)


def test_probe_rejects_invalid_memory_fraction(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    runtime_python = tmp_path / "python"
    runtime_python.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        probe_model_capabilities(
            model_path,
            runtime_python=runtime_python,
            gpu_memory_utilization=0,
        )


def test_probe_preserves_virtualenv_python_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    base_python = tmp_path / "base-python"
    base_python.write_text("", encoding="utf-8")
    venv_python = tmp_path / "venv-python"
    venv_python.symlink_to(base_python)
    captured: dict[str, list[str]] = {}

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if command[0] == "git":
            return subprocess.CompletedProcess(command, 0, "test-commit\n", "")
        captured["command"] = command
        output = Path(command[command.index("--output") + 1])
        output.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "ok",
                    "vllm_load_status": "not_run",
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    probe_model_capabilities(model_path, runtime_python=venv_python)
    assert captured["command"][0] == str(venv_python.absolute())
    assert captured["command"][0] != str(base_python.resolve())
