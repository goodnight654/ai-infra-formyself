"""Typed training configuration."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


def _path(value: str | Path, base: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    combined = base / expanded if not expanded.is_absolute() else expanded
    return Path(os.path.abspath(combined))


@dataclass(frozen=True)
class TrainConfig:
    name: str
    model_path: Path
    tokenizer_path: Path
    dataset_path: Path
    output_dir: Path
    result_dir: Path
    mode: str = "single"
    algorithm: str = "sft"
    seed: int = 20260715
    max_steps: int = 4
    batch_size_per_rank: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    max_seq_len: int = 128
    bf16: bool = True
    fused_adamw: bool = True
    activation_checkpointing: bool = False
    replicate_data_for_correctness: bool = True
    lora_enabled: bool = True
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] = ("q_proj", "v_proj")
    qlora_enabled: bool = False
    qlora_quant_type: str = "nf4"
    qlora_double_quant: bool = True
    torch_compile_enabled: bool = False
    torch_compile_backend: str = "inductor"
    torch_compile_mode: str = "default"
    torch_compile_dynamic: bool = False
    attention_implementation: str = "sdpa"
    save_every_steps: int = 2
    profiler_enabled: bool = True
    profiler_steps: int = 2
    nccl_p2p_disable: bool = True
    source_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return {
            key: (
                str(value)
                if isinstance(value, Path)
                else list(value)
                if isinstance(value, tuple)
                else value
            )
            for key, value in payload.items()
        }


def load_train_config(path: Path) -> TrainConfig:
    path = Path(path).expanduser().absolute()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("training config must be a YAML mapping")
    base = path.parent
    model = dict(data.get("model") or {})
    train = dict(data.get("train") or {})
    model_path = _path(model["path"], base)
    tokenizer_path = _path(model.get("tokenizer_path", model["path"]), base)
    config = TrainConfig(
        name=str(data.get("name") or path.stem),
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        dataset_path=_path(train.pop("dataset_path"), base),
        output_dir=_path(train.pop("output_dir", "../../outputs/train"), base),
        result_dir=_path(train.pop("result_dir", "../../artifacts/m3"), base),
        lora_targets=tuple(train.pop("lora_targets", ("q_proj", "v_proj"))),
        source_path=path,
        **train,
    )
    validate_train_config(config)
    return config


def validate_train_config(config: TrainConfig) -> None:
    if config.algorithm != "sft":
        raise ValueError("M3 train config currently supports algorithm=sft")
    if config.mode not in {"single", "ddp", "fsdp2"}:
        raise ValueError("mode must be single, ddp, or fsdp2")
    if not config.model_path.is_dir() or not config.tokenizer_path.is_dir():
        raise FileNotFoundError("model/tokenizer path does not exist")
    if not config.dataset_path.is_file():
        raise FileNotFoundError(f"dataset does not exist: {config.dataset_path}")
    positive = (
        config.max_steps,
        config.batch_size_per_rank,
        config.gradient_accumulation_steps,
        config.max_seq_len,
        config.lora_rank,
        config.save_every_steps,
        config.profiler_steps,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("training counts and lengths must be positive")
    if config.learning_rate <= 0 or config.lora_alpha <= 0:
        raise ValueError("learning_rate and lora_alpha must be positive")
    if not 0 <= config.lora_dropout < 1:
        raise ValueError("lora_dropout must be in [0, 1)")
    if not config.lora_targets:
        raise ValueError("at least one LoRA target is required")
    if config.qlora_enabled and not config.lora_enabled:
        raise ValueError("QLoRA requires lora_enabled=true")
    if config.qlora_enabled and config.mode != "single":
        raise ValueError("the audited QLoRA path currently supports mode=single")
    if config.qlora_quant_type not in {"nf4", "fp4"}:
        raise ValueError("qlora_quant_type must be nf4 or fp4")
    if config.torch_compile_enabled and config.mode == "fsdp2":
        raise ValueError("the audited torch.compile path currently excludes fsdp2")
    if not config.torch_compile_backend:
        raise ValueError("torch_compile_backend must be non-empty")
    if not config.torch_compile_mode:
        raise ValueError("torch_compile_mode must be non-empty")
    if config.attention_implementation not in {"eager", "sdpa", "flash_attention_2"}:
        raise ValueError(
            "attention_implementation must be eager, sdpa, or flash_attention_2"
        )
