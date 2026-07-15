from __future__ import annotations

import sys
from pathlib import Path

from kvforge.hardware.topology import collect_hardware_profile, run_command


def test_run_command_preserves_nonzero_exit() -> None:
    result = run_command([sys.executable, "-c", "import sys; print('bad'); sys.exit(3)"])
    assert result.status == "error"
    assert result.returncode == 3
    assert result.stdout == "bad"


def test_profile_writes_both_artifacts(tmp_path: Path) -> None:
    linked_python = tmp_path / "python-from-venv-like-path"
    linked_python.symlink_to(sys.executable)
    result = collect_hardware_profile(
        tmp_path,
        extra_python=[linked_python],
        timeout_sec=2,
    )
    assert result["schema_version"] == 1
    assert (tmp_path / "hardware_manifest.json").is_file()
    assert (tmp_path / "environment.lock").is_file()
    assert len(result["python_environments"]) == 2
