"""Typed configuration for online GRPO experiments."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


def _path(value: str | Path, base: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return Path(os.path.abspath(base / expanded if not expanded.is_absolute() else expanded))


@dataclass(frozen=True)
class RLConfig:
    name: str
    model_path: Path
    tokenizer_path: Path
    dataset_path: Path
    output_dir: Path
    result_dir: Path
    replay_path: Path
    policy_state_path: Path
    placement: str = "split"
    algorithm: str = "grpo"
    rollout_backend: str = "vllm"
    rollout_schedule: str = "synchronous"
    max_policy_lag: int = 0
    vllm_url: str = "http://127.0.0.1:8051"
    served_model_name: str = "qwen2.5-0.5b-instruct"
    weight_transfer_backend: str = "nccl"
    train_device: int = 0
    seed: int = 20260715
    max_steps: int = 2
    prompts_per_step: int = 2
    num_generations: int = 4
    max_prompt_len: int = 128
    max_completion_len: int = 32
    temperature: float = 0.8
    top_p: float = 0.95
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    clip_epsilon: float = 0.2
    beta: float = 0.0
    grpo_loss_backend: str = "pytorch"
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] = ("q_proj", "v_proj")
    reward_weights: tuple[tuple[str, float], ...] = (
        ("exact_answer", 2.0),
        ("strict_answer_format", 0.5),
        ("numeric_proximity", 0.5),
        ("concise_answer", 0.1),
    )
    save_every_steps: int = 1
    sleep_level: int = 0
    partial_wake: bool = True
    reset_prefix_cache: bool = True
    nccl_master_port: int = 29571
    packed_transfer: bool = True
    transfer_buffer_mib: int = 64
    request_timeout_sec: float = 300.0
    source_path: Path | None = None

    @property
    def reward_weight_map(self) -> dict[str, float]:
        return dict(self.reward_weights)

    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, tuple):
                return [convert(item) for item in value]
            return value

        return {key: convert(value) for key, value in asdict(self).items()}


def load_rl_config(path: Path) -> RLConfig:
    path = Path(path).expanduser().absolute()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("RL config must be a YAML mapping")
    base = path.parent
    model = dict(data.get("model") or {})
    rl = dict(data.get("rl") or {})
    reward_weights = rl.pop("reward_weights", None)
    if reward_weights is None:
        parsed_rewards = RLConfig.__dataclass_fields__["reward_weights"].default
    elif isinstance(reward_weights, dict):
        parsed_rewards = tuple((str(name), float(weight)) for name, weight in reward_weights.items())
    else:
        raise ValueError("reward_weights must be a YAML mapping")
    lora_targets = tuple(rl.pop("lora_targets", ("q_proj", "v_proj")))
    config = RLConfig(
        name=str(data.get("name") or path.stem),
        model_path=_path(model["path"], base),
        tokenizer_path=_path(model.get("tokenizer_path", model["path"]), base),
        dataset_path=_path(rl.pop("dataset_path"), base),
        output_dir=_path(rl.pop("output_dir", "../../outputs/rl"), base),
        result_dir=_path(rl.pop("result_dir", "../../artifacts/m4"), base),
        replay_path=_path(rl.pop("replay_path", "../../benchmarks/raw/m4_rollouts.jsonl"), base),
        policy_state_path=_path(rl.pop("policy_state_path", "../../artifacts/m4_policy_state.json"), base),
        lora_targets=lora_targets,
        reward_weights=parsed_rewards,
        source_path=path,
        **rl,
    )
    validate_rl_config(config)
    return config


def validate_rl_config(config: RLConfig) -> None:
    if config.algorithm != "grpo":
        raise ValueError("RL config requires algorithm=grpo")
    if config.placement not in {"split", "colocate"}:
        raise ValueError("placement must be split or colocate")
    if config.rollout_backend not in {"vllm", "transformers"}:
        raise ValueError("rollout_backend must be vllm or transformers")
    if config.rollout_schedule not in {"synchronous", "asynchronous_prefetch"}:
        raise ValueError("rollout_schedule must be synchronous or asynchronous_prefetch")
    if config.max_policy_lag < 0:
        raise ValueError("max_policy_lag must be non-negative")
    if config.rollout_schedule == "synchronous" and config.max_policy_lag != 0:
        raise ValueError("synchronous rollout requires max_policy_lag=0")
    if config.rollout_schedule == "asynchronous_prefetch":
        if config.max_policy_lag != 1:
            raise ValueError("asynchronous_prefetch requires max_policy_lag=1")
        if config.placement != "split" or config.rollout_backend != "vllm":
            raise ValueError("asynchronous_prefetch requires split vLLM placement")
    if config.weight_transfer_backend not in {"nccl", "ipc", "none"}:
        raise ValueError("weight_transfer_backend must be nccl, ipc, or none")
    expected = "nccl" if config.placement == "split" else "ipc"
    if config.rollout_backend == "vllm" and config.weight_transfer_backend not in {expected, "none"}:
        raise ValueError(f"{config.placement} placement requires {expected} weight transfer")
    for path in (config.model_path, config.tokenizer_path):
        if not path.is_dir():
            raise FileNotFoundError(path)
    if not config.dataset_path.is_file():
        raise FileNotFoundError(config.dataset_path)
    if min(
        config.max_steps,
        config.prompts_per_step,
        config.num_generations,
        config.max_prompt_len,
        config.max_completion_len,
        config.lora_rank,
        config.save_every_steps,
        config.transfer_buffer_mib,
    ) <= 0:
        raise ValueError("RL counts and lengths must be positive")
    if config.num_generations < 2:
        raise ValueError("GRPO requires num_generations >= 2")
    if not 0 < config.top_p <= 1 or config.temperature < 0:
        raise ValueError("invalid sampling values")
    if not 0 <= config.clip_epsilon < 1 or config.beta < 0:
        raise ValueError("invalid GRPO clipping/KL values")
    if config.grpo_loss_backend not in {"pytorch", "triton"}:
        raise ValueError("grpo_loss_backend must be pytorch or triton")
    if config.learning_rate <= 0 or config.lora_alpha <= 0:
        raise ValueError("learning rate and LoRA alpha must be positive")
    if config.sleep_level not in {0, 1, 2}:
        raise ValueError("sleep_level must be 0, 1, or 2")
    if not config.reward_weights:
        raise ValueError("at least one reward plugin is required")
