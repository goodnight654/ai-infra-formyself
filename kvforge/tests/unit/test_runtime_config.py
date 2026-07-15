from __future__ import annotations

from pathlib import Path

import pytest

from kvforge.runtime.config import load_runtime_config
from kvforge.runtime.placement import decide_placement


def _write_config(tmp_path: Path, mode: str) -> Path:
    model = tmp_path / "model"
    model.mkdir()
    vllm = tmp_path / "vllm"
    vllm.write_text("", encoding="utf-8")
    if mode == "dp":
        mode_fields = """
  tensor_parallel_size: 1
  data_parallel_size: 2
  cuda_devices: [0, 1]
  replica_ports: [8101, 8102]
"""
    elif mode == "tp":
        mode_fields = """
  tensor_parallel_size: 2
  data_parallel_size: 1
  cuda_devices: [0, 1]
"""
    else:
        mode_fields = """
  tensor_parallel_size: 1
  data_parallel_size: 1
  cuda_devices: [0]
"""
    config = tmp_path / f"{mode}.yaml"
    config.write_text(
        f"""
name: test-{mode}
model:
  path: model
  served_name: test
serve:
  parallel_mode: {mode}
  port: 8100
  vllm_bin: vllm
{mode_fields}
""",
        encoding="utf-8",
    )
    return config


@pytest.mark.parametrize("mode", ["single", "tp", "dp"])
def test_valid_modes_produce_expected_placement(tmp_path: Path, mode: str) -> None:
    config = load_runtime_config(_write_config(tmp_path, mode))
    decision = decide_placement(config)
    assert decision.mode == mode
    assert decision.replicas == (2 if mode == "dp" else 1)


def test_dp_public_and_replica_port_must_differ(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "dp")
    text = path.read_text(encoding="utf-8").replace("[8101, 8102]", "[8100, 8102]")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="public DP port"):
        load_runtime_config(path)

