from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvforge.runtime.config import load_runtime_config
from kvforge.runtime.placement import (
    AutoPlacementProfile,
    decide_placement,
    recommend_placement,
    resolve_auto_placement,
)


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


def test_invalid_optimization_level_is_rejected(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    path.write_text(
        path.read_text(encoding="utf-8") + "  optimization_level: 4\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="optimization_level"):
        load_runtime_config(path)


def test_spec_tokens_without_draft_or_method_are_rejected(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    path.write_text(
        path.read_text(encoding="utf-8") + "  spec_tokens: 3\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="spec_model or spec_method"):
        load_runtime_config(path)


def test_lmcache_config_requires_lmcache_connector(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    lmcache = tmp_path / "lmcache.yaml"
    lmcache.write_text("local_cpu: true\n", encoding="utf-8")
    path.write_text(
        path.read_text(encoding="utf-8")
        + "  lmcache_config_file: lmcache.yaml\n"
        + "  kv_transfer_config:\n"
        + "    kv_connector: NixlConnector\n"
        + "    kv_role: kv_both\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="LMCache KV connector"):
        load_runtime_config(path)


def test_kv_transfer_requires_connector_and_role(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    path.write_text(
        path.read_text(encoding="utf-8")
        + "  kv_transfer_config:\n"
        + "    kv_connector: LMCacheConnectorV1Dynamic\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="kv_connector and kv_role"):
        load_runtime_config(path)


def test_runtime_lora_update_requires_lora_engine(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    path.write_text(
        path.read_text(encoding="utf-8")
        + "  allow_runtime_lora_updating: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires enable_lora"):
        load_runtime_config(path)


def test_lora_cpu_capacity_must_cover_active_slots(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    path.write_text(
        path.read_text(encoding="utf-8")
        + "  enable_lora: true\n"
        + "  max_loras: 2\n"
        + "  max_cpu_loras: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="greater than or equal"):
        load_runtime_config(path)


def _auto_manifests(tmp_path: Path, *, weight_bytes: int) -> tuple[Path, Path]:
    hardware = tmp_path / "hardware.json"
    hardware.write_text(
        json.dumps(
            {
                "summary": {"gpu_count": 2},
                "commands": {
                    "gpu_query": {
                        "stdout": (
                            "0, Test GPU, uuid-0, 0000:01:00.0, 98304\n"
                            "1, Test GPU, uuid-1, 0000:02:00.0, 98304"
                        )
                    },
                    "gpu_topology": {"stdout": "GPU0  X PHB\nGPU1 PHB X"},
                },
            }
        ),
        encoding="utf-8",
    )
    model = tmp_path / "model-manifest.json"
    model.write_text(
        json.dumps(
            {
                "weight_bytes_on_disk": weight_bytes,
                "kv_estimate": {"bytes_per_token": 12_288},
            }
        ),
        encoding="utf-8",
    )
    return hardware, model


def test_auto_placement_prefers_dp_for_fitting_concurrent_workload(tmp_path: Path) -> None:
    hardware, model = _auto_manifests(tmp_path, weight_bytes=1_000_000_000)
    profile = AutoPlacementProfile.from_artifacts(
        hardware,
        model,
        input_tokens=2048,
        output_tokens=128,
        concurrency=32,
    )
    decision = recommend_placement(profile)
    assert decision.mode == "dp"
    assert decision.automatic
    assert decision.interconnect == "pcie"
    assert decision.required_kv_tokens == 32 * (2048 + 128)


def test_auto_placement_uses_tp_only_when_single_replica_does_not_fit(tmp_path: Path) -> None:
    hardware, model = _auto_manifests(tmp_path, weight_bytes=110 * 1024**3)
    profile = AutoPlacementProfile.from_artifacts(
        hardware,
        model,
        input_tokens=128,
        output_tokens=128,
        concurrency=1,
        objective="capacity",
    )
    decision = recommend_placement(profile)
    assert decision.mode == "tp"
    assert not decision.candidate_memory[0]["fits"]
    assert decision.candidate_memory[2]["fits"]


def test_auto_config_is_resolved_to_an_executable_dp_config(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    vllm = tmp_path / "vllm"
    vllm.write_text("", encoding="utf-8")
    hardware, model_manifest = _auto_manifests(tmp_path, weight_bytes=1_000_000_000)
    config_path = tmp_path / "auto.yaml"
    config_path.write_text(
        f"""
name: test-auto
model:
  path: model
  served_name: test
serve:
  parallel_mode: auto
  port: 8100
  vllm_bin: vllm
  cuda_devices: [0, 1]
  replica_ports: [8101, 8102]
  auto_hardware_manifest: {hardware.name}
  auto_model_manifest: {model_manifest.name}
  auto_input_tokens: 2048
  auto_output_tokens: 128
  auto_concurrency: 32
""",
        encoding="utf-8",
    )
    config = load_runtime_config(config_path)
    resolved, decision = resolve_auto_placement(config)
    assert decision.mode == "dp"
    assert resolved.serve.parallel_mode == "dp"
    assert resolved.serve.data_parallel_size == 2
    assert resolved.serve.cuda_devices == (0, 1)
