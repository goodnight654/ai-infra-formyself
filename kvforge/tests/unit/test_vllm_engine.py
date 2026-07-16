from __future__ import annotations

import json
from pathlib import Path

from kvforge.runtime.config import load_runtime_config
from kvforge.serve.vllm_engine import build_engine_spec
from test_runtime_config import _write_config


def test_tp_engine_uses_local_fallback_and_two_visible_devices(tmp_path: Path) -> None:
    config = load_runtime_config(_write_config(tmp_path, "tp"))
    spec = build_engine_spec(config)
    assert "--disable-custom-all-reduce" in spec.command
    assert spec.environment["NCCL_P2P_DISABLE"] == "1"
    assert spec.environment["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_dp_replica_spec_is_single_gpu_and_single_tp(tmp_path: Path) -> None:
    config = load_runtime_config(_write_config(tmp_path, "dp"))
    spec = build_engine_spec(config, port=8101, cuda_devices=(0,), name="replica-0")
    tp_index = spec.command.index("--tensor-parallel-size")
    assert spec.command[tp_index + 1] == "1"
    assert spec.environment["CUDA_VISIBLE_DEVICES"] == "0"


def test_calibrated_fp8_config_enables_dynamic_scale_flag() -> None:
    config = load_runtime_config(Path("configs/serve/qwen_m5_kv_fp8_calibrated.yaml"))
    spec = build_engine_spec(config)
    assert config.serve.kv_cache_dtype == "fp8"
    assert "--calculate-kv-scales" in spec.command


def test_explicit_optimization_level_is_forwarded_to_vllm(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    path.write_text(
        path.read_text(encoding="utf-8") + "  optimization_level: 3\n",
        encoding="utf-8",
    )
    spec = build_engine_spec(load_runtime_config(path))
    index = spec.command.index("--optimization-level")
    assert spec.command[index + 1] == "3"


def test_omitted_optimization_level_preserves_vllm_default(tmp_path: Path) -> None:
    spec = build_engine_spec(load_runtime_config(_write_config(tmp_path, "single")))
    assert "--optimization-level" not in spec.command


def test_model_runner_environment_can_be_pinned_to_v1(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    path.write_text(
        path.read_text(encoding="utf-8") + "  use_v2_model_runner: false\n",
        encoding="utf-8",
    )
    spec = build_engine_spec(load_runtime_config(path))
    assert spec.environment["VLLM_USE_V2_MODEL_RUNNER"] == "0"


def test_draft_model_and_speculative_tokens_are_forwarded(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    draft = tmp_path / "draft"
    draft.mkdir()
    path.write_text(
        path.read_text(encoding="utf-8")
        + "  spec_model: draft\n  spec_tokens: 3\n",
        encoding="utf-8",
    )
    spec = build_engine_spec(load_runtime_config(path))
    model_index = spec.command.index("--spec-model")
    tokens_index = spec.command.index("--spec-tokens")
    assert spec.command[model_index + 1] == str(draft)
    assert spec.command[tokens_index + 1] == "3"


def test_lmcache_kv_transfer_and_config_file_are_forwarded(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    lmcache = tmp_path / "lmcache.yaml"
    lmcache.write_text("local_cpu: true\n", encoding="utf-8")
    path.write_text(
        path.read_text(encoding="utf-8")
        + "  lmcache_config_file: lmcache.yaml\n"
        + "  kv_transfer_config:\n"
        + "    kv_connector: LMCacheConnectorV1Dynamic\n"
        + "    kv_role: kv_both\n"
        + "    kv_connector_module_path: lmcache.integration.vllm.lmcache_connector_v1\n",
        encoding="utf-8",
    )
    spec = build_engine_spec(load_runtime_config(path))
    index = spec.command.index("--kv-transfer-config")
    transfer = json.loads(spec.command[index + 1])
    assert transfer["kv_connector"] == "LMCacheConnectorV1Dynamic"
    assert transfer["kv_role"] == "kv_both"
    assert spec.environment["LMCACHE_CONFIG_FILE"] == str(lmcache)
    assert spec.environment["PYTHONHASHSEED"] == "0"


def test_dynamic_lora_flags_and_local_update_gate_are_forwarded(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    path.write_text(
        path.read_text(encoding="utf-8")
        + "  enable_lora: true\n"
        + "  max_lora_rank: 8\n"
        + "  max_loras: 1\n"
        + "  max_cpu_loras: 2\n"
        + "  lora_dtype: bfloat16\n"
        + "  allow_runtime_lora_updating: true\n",
        encoding="utf-8",
    )
    spec = build_engine_spec(load_runtime_config(path))
    assert "--enable-lora" in spec.command
    for flag, expected in (
        ("--max-lora-rank", "8"),
        ("--max-loras", "1"),
        ("--max-cpu-loras", "2"),
        ("--lora-dtype", "bfloat16"),
    ):
        index = spec.command.index(flag)
        assert spec.command[index + 1] == expected
    assert spec.environment["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "1"


def test_mfu_metrics_flag_is_forwarded(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "single")
    path.write_text(
        path.read_text(encoding="utf-8") + "  enable_mfu_metrics: true\n",
        encoding="utf-8",
    )
    spec = build_engine_spec(load_runtime_config(path))
    assert "--enable-mfu-metrics" in spec.command
