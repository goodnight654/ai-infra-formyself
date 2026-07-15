from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvforge.models.registry import (
    attach_capability_probe,
    detect_quantization_method,
    inspect_model,
    kv_bytes_per_token,
)


def test_qwen_style_gqa_config_and_kv_capacity(tmp_path: Path) -> None:
    config = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "num_hidden_layers": 24,
        "hidden_size": 896,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "torch_dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    manifest = inspect_model(tmp_path, kv_dtype="bf16", available_kv_memory_gib=1.0)
    assert manifest["structure"]["attention_type"] == "GQA"
    assert manifest["structure"]["head_dim"] == 64
    assert manifest["kv_estimate"]["bytes_per_token"] == 12_288
    assert manifest["kv_estimate"]["estimated_total_token_capacity"] == 87_381
    assert manifest["checkpoint_quantization_method"] is None
    assert not manifest["quantization_capabilities"]["fp8"][
        "checkpoint_declares_format"
    ]


def test_invalid_kv_dimension_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        kv_bytes_per_token(
            num_layers=0,
            num_kv_heads=2,
            head_dim=64,
            bytes_per_element=2,
        )


def test_safetensors_header_provides_exact_stored_parameter_count(tmp_path: Path) -> None:
    config = {
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    header = json.dumps(
        {
            "weight": {
                "dtype": "F32",
                "shape": [2, 3],
                "data_offsets": [0, 24],
            }
        }
    ).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + bytes(24)
    )
    manifest = inspect_model(tmp_path)
    assert manifest["stored_tensors"]["parameter_count"] == 6
    assert manifest["stored_tensors"]["tensor_count"] == 1
    assert manifest["stored_tensors"]["dtype_elements"] == {"F32": 6}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("fp8", "fp8"),
        ("fbgemm_fp8", "fp8"),
        ("awq_marlin", "awq"),
        ("auto-awq", "awq"),
        ("gptq_marlin", "gptq"),
        ("auto_gptq", "gptq"),
        ("unknown_future_format", "unknown_future_format"),
    ],
)
def test_quantization_method_aliases_are_normalized(raw: str, expected: str) -> None:
    config = {"quantization_config": {"quant_method": raw}}
    assert detect_quantization_method(config) == expected


def test_quantization_method_is_none_for_native_checkpoint() -> None:
    assert detect_quantization_method({"torch_dtype": "bfloat16"}) is None


def test_capability_probe_is_summarized_into_model_manifest(tmp_path: Path) -> None:
    manifest = {
        "model_path": "/model",
        "vllm_load_status": "not_probed",
        "quantization_capabilities": {},
    }
    artifact = tmp_path / "probe.json"
    probe = {
        "status": "ok",
        "vllm_load_status": "load_and_generate_ok",
        "formats": {"fp8": {"runtime_format_supported": True}},
        "runtime": {"vllm": "0.25.1"},
        "load_smoke": {"status": "ok"},
        "probe_process": {"stdout": "large log must not be copied"},
    }
    result = attach_capability_probe(manifest, probe, probe_artifact=artifact)
    assert result["vllm_load_status"] == "load_and_generate_ok"
    assert result["quantization_capabilities"]["fp8"]["runtime_format_supported"]
    assert result["vllm_capability_probe"]["artifact"] == str(artifact.resolve())
    assert "probe_process" not in result["vllm_capability_probe"]
