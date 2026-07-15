"""Local Hugging Face checkpoint inspection without importing Transformers."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any


DTYPE_BYTES = {
    "fp32": 4,
    "float32": 4,
    "fp16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
    "fp8": 1,
}

QUANTIZATION_ALIASES = {
    "fp8": "fp8",
    "fbgemm_fp8": "fp8",
    "compressed-tensors-fp8": "fp8",
    "awq": "awq",
    "auto_awq": "awq",
    "awq_marlin": "awq",
    "gptq": "gptq",
    "auto_gptq": "gptq",
    "gptq_marlin": "gptq",
}


def kv_bytes_per_token(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_element: int,
) -> int:
    values = (num_layers, num_kv_heads, head_dim, bytes_per_element)
    if any(value <= 0 for value in values):
        raise ValueError("KV dimensions and element size must be positive")
    return 2 * num_layers * num_kv_heads * head_dim * bytes_per_element


def _first(config: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = config.get(key)
        if value is not None:
            return value
    return default


def detect_quantization_method(config: dict[str, Any]) -> str | None:
    """Normalize the checkpoint-declared weight quantization method.

    This deliberately describes the files on disk. Runtime support is probed
    separately because a vLLM installation supporting AWQ does not turn an
    unquantized BF16 checkpoint into an AWQ checkpoint.
    """

    quantization = config.get("quantization_config")
    if not isinstance(quantization, dict):
        return None
    raw = _first(quantization, "quant_method", "method", "format")
    if raw is None:
        return None
    normalized = str(raw).strip().lower().replace("-", "_")
    return QUANTIZATION_ALIASES.get(normalized, normalized)


def attach_capability_probe(
    manifest: dict[str, Any],
    probe: dict[str, Any],
    *,
    probe_artifact: Path | None = None,
) -> dict[str, Any]:
    """Attach summarized runtime truth without duplicating verbose engine logs."""

    result = deepcopy(manifest)
    formats = probe.get("formats")
    if not isinstance(formats, dict):
        raise ValueError("capability probe is missing formats")
    result["quantization_capabilities"] = deepcopy(formats)
    result["vllm_load_status"] = probe.get("vllm_load_status", "unknown")
    result["vllm_capability_probe"] = {
        "artifact": str(Path(probe_artifact).resolve()) if probe_artifact else None,
        "status": probe.get("status"),
        "runtime": deepcopy(probe.get("runtime")),
        "hardware": deepcopy(probe.get("hardware")),
        "architecture": deepcopy(probe.get("architecture")),
        "load_smoke": deepcopy(probe.get("load_smoke")),
        "provenance": deepcopy(probe.get("provenance")),
    }
    return result


def _weight_files(model_path: Path) -> list[dict[str, Any]]:
    patterns = ("*.safetensors", "*.bin", "*.pt", "*.pth")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(model_path.glob(pattern))
    return [
        {"name": path.name, "bytes": path.stat().st_size}
        for path in sorted(set(files))
        if path.is_file()
    ]


def _safetensors_parameter_summary(model_path: Path) -> dict[str, Any]:
    """Read safetensors headers directly and count stored tensor elements."""

    tensor_count = 0
    parameter_count = 0
    dtype_elements: dict[str, int] = {}
    for path in sorted(model_path.glob("*.safetensors")):
        with path.open("rb") as handle:
            header_length_raw = handle.read(8)
            if len(header_length_raw) != 8:
                raise ValueError(f"invalid safetensors header length: {path}")
            header_length = int.from_bytes(header_length_raw, "little")
            header = json.loads(handle.read(header_length).decode("utf-8"))
        for name, metadata in header.items():
            if name == "__metadata__":
                continue
            shape = [int(value) for value in metadata["shape"]]
            numel = math.prod(shape)
            dtype = str(metadata["dtype"])
            tensor_count += 1
            parameter_count += numel
            dtype_elements[dtype] = dtype_elements.get(dtype, 0) + numel
    return {
        "tensor_count": tensor_count,
        "parameter_count": parameter_count or None,
        "dtype_elements": dtype_elements,
    }


def inspect_model(
    model_path: Path,
    *,
    kv_dtype: str = "bf16",
    available_kv_memory_gib: float | None = None,
) -> dict[str, Any]:
    model_path = Path(model_path).expanduser().resolve()
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing Hugging Face config: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    num_layers = int(_first(config, "num_hidden_layers", "n_layer"))
    hidden_size = int(_first(config, "hidden_size", "n_embd"))
    num_attention_heads = int(_first(config, "num_attention_heads", "n_head"))
    num_kv_heads = int(
        _first(config, "num_key_value_heads", "num_kv_heads", default=num_attention_heads)
    )
    head_dim = int(_first(config, "head_dim", default=hidden_size // num_attention_heads))
    if hidden_size % num_attention_heads != 0 and "head_dim" not in config:
        raise ValueError("hidden_size is not divisible by num_attention_heads")
    if num_kv_heads == 1 and num_attention_heads > 1:
        attention_type = "MQA"
    elif num_kv_heads < num_attention_heads:
        attention_type = "GQA"
    else:
        attention_type = "MHA"
    if config.get("use_mla"):
        attention_type = "MLA"

    try:
        bytes_per_element = DTYPE_BYTES[kv_dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported KV dtype: {kv_dtype}") from exc
    per_token = kv_bytes_per_token(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        bytes_per_element=bytes_per_element,
    )
    capacity = None
    if available_kv_memory_gib is not None:
        if available_kv_memory_gib <= 0:
            raise ValueError("available_kv_memory_gib must be positive")
        capacity = int(available_kv_memory_gib * 1024**3 // per_token)

    weight_files = _weight_files(model_path)
    safetensors_summary = _safetensors_parameter_summary(model_path)
    checkpoint_quantization = detect_quantization_method(config)
    return {
        "schema_version": 1,
        "model_path": str(model_path),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures", []),
        "dtype_declared": _first(config, "torch_dtype", "dtype"),
        "structure": {
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "vocab_size": config.get("vocab_size"),
            "context_length": _first(
                config, "max_position_embeddings", "n_positions", "seq_length"
            ),
            "attention_type": attention_type,
        },
        "quantization_config": config.get("quantization_config"),
        "checkpoint_quantization_method": checkpoint_quantization,
        "quantization_capabilities": {
            name: {
                "checkpoint_declares_format": checkpoint_quantization == name,
                "runtime_status": "not_probed",
            }
            for name in ("fp8", "awq", "gptq")
        },
        "weight_files": weight_files,
        "weight_bytes_on_disk": sum(item["bytes"] for item in weight_files),
        "stored_tensors": safetensors_summary,
        "kv_estimate": {
            "dtype": kv_dtype,
            "bytes_per_element": bytes_per_element,
            "bytes_per_token": per_token,
            "available_kv_memory_gib": available_kv_memory_gib,
            "estimated_total_token_capacity": capacity,
            "scope": "theoretical model KV only; excludes allocator/block metadata",
        },
        "vllm_load_status": "not_probed",
    }
