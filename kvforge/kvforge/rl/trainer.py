"""End-to-end GRPO loop with vLLM rollout and versioned weight synchronization."""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from kvforge.kv.lifecycle import EngineLifecycle, LifecycleController
from kvforge.kv.policy_version import PolicyVersionManager
from kvforge.rl.checkpoint import load_rl_checkpoint, save_rl_checkpoint
from kvforge.rl.config import RLConfig
from kvforge.rl.data import examples_for_step, load_rl_examples
from kvforge.rl.grpo import GRPOAlgorithm
from kvforge.rl.replay_buffer import ReplayBuffer
from kvforge.rl.rewards import RewardInput, score_completion
from kvforge.rl.rollout_manager import TransformersRolloutBackend, VLLMRolloutBackend
from kvforge.rl.weight_sync import (
    VLLMControlClient,
    WeightSynchronizer,
    merged_hf_state,
    parameter_hash,
    vllm_canonical_state,
)
from kvforge.train.lora import LoRAEnabled, inject_lora, trainable_parameter_hash


def _git_commit(start: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=start, check=True, capture_output=True, text=True
    ).stdout.strip()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _build_token_batch(
    tokenizer: Any,
    prompts: list[str],
    completions: list[str],
    *,
    max_prompt_len: int,
    max_completion_len: int,
    device: torch.device,
) -> tuple[dict[str, Tensor], Tensor, list[int]]:
    rows: list[list[int]] = []
    completion_starts: list[int] = []
    completion_lengths: list[int] = []
    eos = tokenizer.eos_token_id
    for prompt, completion in zip(prompts, completions):
        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"][-max_prompt_len:]
        completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"][:max_completion_len]
        if not completion_ids:
            if eos is None:
                raise ValueError("empty completion and tokenizer has no EOS token")
            completion_ids = [int(eos)]
        rows.append(prompt_ids + completion_ids)
        completion_starts.append(len(prompt_ids))
        completion_lengths.append(len(completion_ids))
    width = max(len(row) for row in rows)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    if pad is None:
        raise ValueError("tokenizer needs pad_token_id or eos_token_id")
    input_ids = torch.full((len(rows), width), int(pad), dtype=torch.long, device=device)
    attention = torch.zeros_like(input_ids)
    completion_mask = torch.zeros((len(rows), width - 1), dtype=torch.float32, device=device)
    for index, (row, start, length) in enumerate(zip(rows, completion_starts, completion_lengths)):
        input_ids[index, : len(row)] = torch.tensor(row, device=device)
        attention[index, : len(row)] = 1
        # Logit position j predicts token j+1. Completion begins at token `start`.
        completion_mask[index, max(0, start - 1) : start + length - 1] = 1
    return {"input_ids": input_ids, "attention_mask": attention}, completion_mask, completion_lengths


def _token_log_probs(model: nn.Module, batch: dict[str, Tensor]) -> Tensor:
    # LoRA parameters remain FP32 for optimizer stability while the frozen base
    # is BF16. Autocast performs the projection matmuls in a compatible dtype
    # without downcasting the stored trainable parameters.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(**batch, use_cache=False).logits[:, :-1, :].float()
    targets = batch["input_ids"][:, 1:]
    return torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def _probe(
    backend: Any,
    *,
    prompt: str,
    seed: int,
    cache_salt: str,
    max_tokens: int,
) -> dict[str, Any]:
    rollouts = backend.generate(
        [prompt],
        num_generations=1,
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        seed=seed,
        cache_salt=cache_salt,
    )
    return rollouts[0].to_dict()


def run_grpo(
    config: RLConfig,
    *,
    resume_from: Path | None = None,
    max_steps_override: int | None = None,
) -> dict[str, Any]:
    if max_steps_override is not None:
        if max_steps_override <= 0:
            raise ValueError("max_steps_override must be positive")
        config = replace(config, max_steps=max_steps_override)
    if config.weight_transfer_backend == "nccl":
        os.environ["NCCL_P2P_DISABLE"] = "1"
    if config.weight_transfer_backend == "ipc":
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        # vLLM's HTTP IPC sender uses requests internally, which honors proxy
        # environment variables. Keep its same-node CUDA handle payload local.
        for key in ("NO_PROXY", "no_proxy"):
            current = [item.strip() for item in os.environ.get(key, "").split(",") if item.strip()]
            for host in ("127.0.0.1", "localhost"):
                if host not in current:
                    current.append(host)
            os.environ[key] = ",".join(current)

    device = torch.device(f"cuda:{config.train_device}")
    torch.cuda.set_device(device)
    _seed_everything(config.seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_path, local_files_only=True, dtype=torch.bfloat16
    )
    model.config.use_cache = False
    lora_report = inject_lora(
        model,
        targets=config.lora_targets,
        rank=config.lora_rank,
        alpha=config.lora_alpha,
        dropout=config.lora_dropout,
    ).to_dict()
    model.to(device)
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=True,
    )
    examples = load_rl_examples(config.dataset_path)
    replay = ReplayBuffer(config.replay_path)
    start_step = 0
    resume_audit: dict[str, Any] | None = None

    initial_canonical = parameter_hash(vllm_canonical_state(model).items())
    policy_manager = PolicyVersionManager(
        config.policy_state_path, initial_weight_hash=initial_canonical["sha256"]
    )
    if resume_from is not None:
        resume_audit = load_rl_checkpoint(resume_from, model=model, optimizer=optimizer)
        if not resume_audit["hash_match"]:
            raise RuntimeError("RL checkpoint adapter hash mismatch")
        start_step = int(resume_audit["step"])
        policy_manager.restore(resume_audit["policy_state"])
        replay.truncate_after_step(start_step)
    if start_step >= config.max_steps:
        raise ValueError(f"checkpoint step {start_step} is not below target {config.max_steps}")
    initial_trainable_hash = trainable_parameter_hash(model)

    if config.rollout_backend == "vllm":
        backend: Any = VLLMRolloutBackend(
            config.vllm_url, config.served_model_name, config.request_timeout_sec
        )
        control = VLLMControlClient(config.vllm_url, config.request_timeout_sec)
        synchronizer = WeightSynchronizer(
            control,
            config.weight_transfer_backend,
            packed=config.packed_transfer,
            buffer_mib=config.transfer_buffer_mib,
            nccl_master_port=config.nccl_master_port,
        )
        sync_init_s = synchronizer.initialize()
        receiver_initial = control.receiver_hash()
        expected_initial = parameter_hash(vllm_canonical_state(model).items())
    else:
        backend = TransformersRolloutBackend(model, tokenizer, device)
        control = None
        synchronizer = None
        sync_init_s = 0.0
        receiver_initial = None
        expected_initial = initial_canonical

    algorithm = GRPOAlgorithm(
        clip_epsilon=config.clip_epsilon,
        beta=config.beta,
    )
    lifecycle = LifecycleController()
    probe_prompt = examples[0].prompt
    probe_before = _probe(
        backend,
        prompt=probe_prompt,
        seed=config.seed + 9000,
        cache_salt=policy_manager.state.cache_salt,
        max_tokens=config.max_completion_len,
    )
    step_records: list[dict[str, Any]] = []
    training_started = time.perf_counter()
    last_checkpoint: dict[str, Any] | None = None

    for step_index in range(start_step, config.max_steps):
        step_number = step_index + 1
        selected = examples_for_step(examples, step_index, config.prompts_per_step)
        prompts = [example.prompt for example in selected]
        rollout_started = time.perf_counter()
        rollouts = backend.generate(
            prompts,
            num_generations=config.num_generations,
            max_tokens=config.max_completion_len,
            temperature=config.temperature,
            top_p=config.top_p,
            seed=config.seed + step_index * 100,
            cache_salt=policy_manager.state.cache_salt,
        )
        rollout_wall_s = time.perf_counter() - rollout_started
        completions = [rollout.completion for rollout in rollouts]
        expanded_prompts = [rollout.prompt for rollout in rollouts]
        rewards: list[float] = []
        components: list[dict[str, float]] = []
        replay_records: list[dict[str, Any]] = []
        for rollout in rollouts:
            reference = selected[rollout.prompt_index].reference
            reward, component = score_completion(
                RewardInput(rollout.prompt, rollout.completion, reference),
                config.reward_weight_map,
            )
            rewards.append(reward)
            components.append(component)
            replay_records.append(
                {
                    **rollout.to_dict(),
                    "step": step_number,
                    "policy_version": policy_manager.state.policy_version,
                    "cache_salt": policy_manager.state.cache_salt,
                    "reference": reference,
                    "reward": reward,
                    "reward_components": component,
                }
            )
        reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=device).reshape(
            config.prompts_per_step, config.num_generations
        )
        advantages = algorithm.compute_advantages(reward_tensor).reshape(-1)
        batch, completion_mask, completion_lengths = _build_token_batch(
            tokenizer,
            expanded_prompts,
            completions,
            max_prompt_len=config.max_prompt_len,
            max_completion_len=config.max_completion_len,
            device=device,
        )
        with torch.no_grad():
            old_log_probs = _token_log_probs(model, batch)
            with LoRAEnabled(model, False):
                reference_log_probs = _token_log_probs(model, batch) if config.beta else None

        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        update_started = time.perf_counter()
        current_log_probs = _token_log_probs(model, batch)
        loss, loss_metrics = algorithm.compute_loss(
            current_log_probs,
            old_log_probs,
            advantages,
            completion_mask,
            reference_log_probs,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        torch.cuda.synchronize(device)
        update_s = time.perf_counter() - update_started

        adapter_hash = trainable_parameter_hash(model)
        merged = merged_hf_state(model)
        expected_receiver = parameter_hash(vllm_canonical_state(model).items())
        previous_policy = policy_manager.state
        candidate_policy = policy_manager.preview(
            weight_hash=expected_receiver["sha256"], last_sync_step=step_number
        )
        lifecycle_metrics: dict[str, float] = {}
        receiver_hash: dict[str, Any] | None = None
        sync_metrics: dict[str, float] = {}
        try:
            if synchronizer is not None and control is not None:
                lifecycle.transition(EngineLifecycle.PAUSED)
                lifecycle_metrics["pause_s"] = control.pause("wait")
                if config.sleep_level:
                    lifecycle_metrics["sleep_s"] = control.sleep(config.sleep_level)
                    lifecycle.transition(EngineLifecycle.SLEEPING)
                    if config.partial_wake:
                        lifecycle_metrics["wake_weights_s"] = control.wake(("weights",))
                lifecycle.transition(EngineLifecycle.SYNCING)
                sync_metrics = synchronizer.send(merged)
                if config.reset_prefix_cache:
                    lifecycle_metrics["reset_prefix_cache_s"] = control.reset_prefix_cache()
                    lifecycle.record_prefix_reset()
                receiver_hash = control.receiver_hash()
                if receiver_hash["sha256"] != expected_receiver["sha256"]:
                    raise RuntimeError(
                        "receiver weight hash mismatch: "
                        f"expected {expected_receiver['sha256']}, got {receiver_hash['sha256']}"
                    )
                # Publish the logical version only after physical receiver
                # weights and cache reset have both been verified.
                new_policy = policy_manager.commit(candidate_policy)
                if config.sleep_level:
                    tags = ("kv_cache",) if config.partial_wake else ()
                    lifecycle_metrics["wake_kv_s"] = control.wake(tags)
                lifecycle.transition(EngineLifecycle.READY)
                lifecycle_metrics["resume_s"] = control.resume()
            else:
                new_policy = policy_manager.commit(candidate_policy)
        except BaseException:
            if policy_manager.state != previous_policy:
                policy_manager.restore(previous_policy)
            if lifecycle.state != EngineLifecycle.FAILED:
                try:
                    lifecycle.transition(EngineLifecycle.FAILED)
                except ValueError:
                    lifecycle.state = EngineLifecycle.FAILED
            raise

        replay.append(replay_records)
        probe_after = _probe(
            backend,
            prompt=probe_prompt,
            seed=config.seed + 9000,
            cache_salt=new_policy.cache_salt,
            max_tokens=config.max_completion_len,
        )
        record = {
            "step": step_number,
            "loss": float(loss.detach().cpu()),
            "loss_metrics": {name: float(value.cpu()) for name, value in loss_metrics.items()},
            "reward_mean": float(reward_tensor.mean().cpu()),
            "reward_std": float(reward_tensor.std(unbiased=False).cpu()),
            "reward_min": float(reward_tensor.min().cpu()),
            "reward_max": float(reward_tensor.max().cpu()),
            "rewards": rewards,
            "reward_components": components,
            "advantage_group_means": algorithm.compute_advantages(reward_tensor).mean(dim=1).cpu().tolist(),
            "rollout_wall_s": rollout_wall_s,
            "rollout_tokens": sum(completion_lengths),
            "rollout_tokens_per_s": sum(completion_lengths) / rollout_wall_s,
            "update_s": update_s,
            "adapter_hash": adapter_hash,
            "expected_receiver_hash": expected_receiver,
            "receiver_hash": receiver_hash,
            "sync": sync_metrics,
            "lifecycle": lifecycle_metrics,
            "policy": new_policy.to_dict(),
            "probe": probe_after,
        }
        step_records.append(record)
        print(
            f"{config.name} step={step_number} loss={record['loss']:.6f} "
            f"reward={record['reward_mean']:.4f} rollout_tok/s={record['rollout_tokens_per_s']:.2f}",
            flush=True,
        )
        if step_number % config.save_every_steps == 0 or step_number == config.max_steps:
            checkpoint_path = config.output_dir / config.name / f"step-{step_number:06d}"
            last_checkpoint = save_rl_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                step=step_number,
                policy_state=new_policy.to_dict(),
                extra={"config_name": config.name},
            )
            last_checkpoint["path"] = str(checkpoint_path)

    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(Path.cwd()),
        "name": config.name,
        "config": config.to_dict(),
        "placement": config.placement,
        "rollout_backend": config.rollout_backend,
        "weight_transfer_backend": config.weight_transfer_backend,
        "start_step": start_step,
        "target_step": config.max_steps,
        "resume_from": str(resume_from) if resume_from else None,
        "resume_audit": resume_audit,
        "sync_init_s": sync_init_s,
        "expected_initial_receiver_hash": expected_initial,
        "initial_receiver_hash": receiver_initial,
        "initial_hash_match": (
            receiver_initial is None or receiver_initial["sha256"] == expected_initial["sha256"]
        ),
        "initial_trainable_parameter_hash": initial_trainable_hash,
        "final_trainable_parameter_hash": trainable_parameter_hash(model),
        "probe_before": probe_before,
        "probe_after": step_records[-1]["probe"],
        "probe_text_changed": probe_before["completion"] != step_records[-1]["probe"]["completion"],
        "steps": step_records,
        "training_wall_s": time.perf_counter() - training_started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "lora": lora_report,
        "checkpoint": last_checkpoint,
        "policy": policy_manager.state.to_dict(),
        "prefix_reset_count": lifecycle.prefix_reset_count,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nccl": torch.cuda.nccl.version(),
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
        },
    }
    config.result_dir.mkdir(parents=True, exist_ok=True)
    result_path = config.result_dir / f"{config.name}-start{start_step:06d}-end{config.max_steps:06d}.json"
    result["result_path"] = str(result_path)
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result
