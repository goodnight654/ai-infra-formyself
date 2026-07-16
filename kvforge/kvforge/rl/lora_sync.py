"""PEFT-compatible LoRA export and receiver-canonical verification helpers."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from kvforge.train.lora import LoRALinear, logical_parameter_name


@dataclass(frozen=True)
class AdapterExport:
    directory: Path
    config_path: Path
    tensor_path: Path
    tensor_payload_bytes: int
    serialized_tensor_file_bytes: int
    config_file_bytes: int
    total_file_bytes: int
    tensor_count: int
    module_count: int
    rank: int
    alpha: int
    target_modules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("directory", "config_path", "tensor_path"):
            payload[key] = str(payload[key])
        payload["target_modules"] = list(self.target_modules)
        return payload


def hash_named_tensors(weights: Iterable[tuple[str, Tensor]]) -> dict[str, Any]:
    """Hash tensor identity, dtype, shape, and bytes in name-sorted order."""

    digest = hashlib.sha256()
    count = 0
    total_bytes = 0
    names: list[str] = []
    for name, tensor in sorted(weights, key=lambda item: item[0]):
        contiguous = tensor.detach().cpu().contiguous()
        raw = contiguous.view(torch.uint8).numpy().tobytes()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(contiguous.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(raw)
        names.append(name)
        count += 1
        total_bytes += len(raw)
    return {
        "sha256": digest.hexdigest(),
        "parameter_tensors": count,
        "bytes": total_bytes,
        "names": names,
    }


def _lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    modules = [
        (logical_parameter_name(name), module)
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    ]
    if not modules:
        raise ValueError("model contains no KVForge LoRA modules")
    return sorted(modules, key=lambda item: item[0])


def peft_adapter_tensors(model: nn.Module) -> OrderedDict[str, Tensor]:
    """Return raw, unscaled KVForge A/B tensors using PEFT checkpoint keys."""

    output: OrderedDict[str, Tensor] = OrderedDict()
    for name, module in _lora_modules(model):
        prefix = f"base_model.model.{name}"
        output[f"{prefix}.lora_A.weight"] = module.lora_A.detach().cpu().contiguous()
        output[f"{prefix}.lora_B.weight"] = module.lora_B.detach().cpu().contiguous()
    return output


def export_peft_adapter(
    model: nn.Module,
    directory: Path,
    *,
    base_model_name_or_path: str,
) -> AdapterExport:
    """Write the minimal PEFT directory consumed by vLLM's native loader."""

    from safetensors.torch import save_file

    modules = _lora_modules(model)
    ranks = {module.rank for _, module in modules}
    alphas = {module.alpha for _, module in modules}
    if len(ranks) != 1 or len(alphas) != 1:
        raise ValueError("PEFT/vLLM export requires one rank and alpha for all modules")
    rank = ranks.pop()
    alpha_float = alphas.pop()
    if not float(alpha_float).is_integer():
        raise ValueError("vLLM PEFT export requires integer-valued LoRA alpha")
    alpha = int(alpha_float)
    targets = tuple(sorted({name.rsplit(".", 1)[-1] for name, _ in modules}))

    directory = Path(directory).expanduser().absolute()
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "adapter_config.json"
    tensor_path = directory / "adapter_model.safetensors"
    config = {
        "base_model_name_or_path": base_model_name_or_path,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": list(targets),
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tensors = peft_adapter_tensors(model)
    save_file(tensors, str(tensor_path))
    tensor_payload_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in tensors.values()
    )
    config_bytes = config_path.stat().st_size
    tensor_file_bytes = tensor_path.stat().st_size
    return AdapterExport(
        directory=directory,
        config_path=config_path,
        tensor_path=tensor_path,
        tensor_payload_bytes=tensor_payload_bytes,
        serialized_tensor_file_bytes=tensor_file_bytes,
        config_file_bytes=config_bytes,
        total_file_bytes=config_bytes + tensor_file_bytes,
        tensor_count=len(tensors),
        module_count=len(modules),
        rank=rank,
        alpha=alpha,
        target_modules=targets,
    )


_PACKED_PROJECTIONS: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


def _receiver_dtype(value: str | torch.dtype) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    try:
        return mapping[value]
    except KeyError as exc:
        raise ValueError(f"unsupported concrete receiver LoRA dtype: {value}") from exc


def vllm_receiver_adapter_state(
    model: nn.Module,
    *,
    dtype: str | torch.dtype,
) -> OrderedDict[str, Tensor]:
    """Mirror vLLM TP=1 packing, dtype cast, and B-side scaling.

    vLLM loads PEFT tensors on CPU in ``lora_dtype``, packs constituent
    projections (Q/K/V and gate/up), and folds ``alpha / rank`` into B before
    registering the adapter. This representation is therefore the expected
    receiver state, not merely a hash of the trainer's source checkpoint.
    """

    target_dtype = _receiver_dtype(dtype)
    output: OrderedDict[str, Tensor] = OrderedDict()
    for name, module in _lora_modules(model):
        parent, suffix = name.rsplit(".", 1) if "." in name else ("", name)
        receiver_name = name
        slice_index: int | None = None
        for packed_name, constituents in _PACKED_PROJECTIONS.items():
            if suffix in constituents:
                receiver_name = f"{parent}.{packed_name}" if parent else packed_name
                slice_index = constituents.index(suffix)
                break
        if slice_index is None:
            prefix = receiver_name
        else:
            prefix = f"{receiver_name}.slice_{slice_index}"
        # vLLM first casts both source tensors to lora_dtype on CPU. Its
        # PackedLoRALayerWeights.optimize() then performs B *= scaling.
        a = module.lora_A.detach().cpu().to(target_dtype).contiguous()
        b = module.lora_B.detach().cpu().to(target_dtype).contiguous()
        b.mul_(module.scaling)
        output[f"{prefix}.lora_A"] = a
        output[f"{prefix}.lora_B"] = b
    return OrderedDict(sorted(output.items()))


def vllm_receiver_adapter_hash(
    model: nn.Module,
    *,
    dtype: str | torch.dtype,
) -> dict[str, Any]:
    return hash_named_tensors(vllm_receiver_adapter_state(model, dtype=dtype).items())
