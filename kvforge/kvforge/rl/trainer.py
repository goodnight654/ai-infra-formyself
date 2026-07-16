"""End-to-end GRPO loop with vLLM rollout and versioned weight synchronization."""

from __future__ import annotations

import importlib.metadata
import json
import math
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
from kvforge.rl.async_rollout import AsyncRolloutPipeline, RolloutRequest, RolloutResult
from kvforge.rl.checkpoint import load_rl_checkpoint, save_rl_checkpoint
from kvforge.rl.config import RLConfig
from kvforge.rl.data import examples_for_step, load_rl_examples
from kvforge.rl.grpo import GRPOAlgorithm
from kvforge.rl.replay_buffer import ReplayBuffer
from kvforge.rl.rewards import RewardInput, score_completion
from kvforge.rl.rollout_manager import Rollout, TransformersRolloutBackend, VLLMRolloutBackend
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
    completion_token_ids: list[tuple[int, ...]] | None = None,
) -> tuple[dict[str, Tensor], Tensor, list[int]]:
    if len(prompts) != len(completions):
        raise ValueError("prompts and completions must have equal length")
    if completion_token_ids is not None and len(completion_token_ids) != len(completions):
        raise ValueError("completion_token_ids must have one row per completion")
    rows: list[list[int]] = []
    completion_starts: list[int] = []
    completion_lengths: list[int] = []
    eos = tokenizer.eos_token_id
    for index, (prompt, completion) in enumerate(zip(prompts, completions)):
        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"][-max_prompt_len:]
        completion_ids = (
            list(completion_token_ids[index][:max_completion_len])
            if completion_token_ids is not None
            else tokenizer(completion, add_special_tokens=False)["input_ids"][:max_completion_len]
        )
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


def _behavior_log_probs(
    rollouts: list[Rollout],
    completion_mask: Tensor,
    template: Tensor,
) -> Tensor:
    """Place generation-time vLLM log-probs at exact completion positions."""

    if len(rollouts) != completion_mask.shape[0] or template.shape != completion_mask.shape:
        raise ValueError("rollouts, completion mask, and log-prob template must align")
    output = template.detach().clone()
    for row, rollout in enumerate(rollouts):
        positions = completion_mask[row].nonzero(as_tuple=False).flatten()
        values = rollout.token_log_probs
        if len(values) != len(positions):
            raise ValueError(
                f"rollout {row} has {len(values)} behavior log-probs for "
                f"{len(positions)} completion tokens"
            )
        if any(not math.isfinite(value) for value in values):
            raise ValueError(f"rollout {row} contains a non-finite behavior log-probability")
        output[row, positions] = torch.tensor(values, dtype=output.dtype, device=output.device)
    return output


def _rollout_request(
    config: RLConfig,
    *,
    step_index: int,
    prompts: list[str],
    policy_version: int,
    cache_salt: str,
) -> RolloutRequest:
    return RolloutRequest(
        step=step_index + 1,
        prompts=tuple(prompts),
        policy_version=policy_version,
        cache_salt=cache_salt,
        num_generations=config.num_generations,
        max_tokens=config.max_completion_len,
        temperature=config.temperature,
        top_p=config.top_p,
        seed=config.seed + step_index * 100,
    )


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
        loss_backend=config.grpo_loss_backend,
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
    async_pipeline = (
        AsyncRolloutPipeline(backend)
        if config.rollout_schedule == "asynchronous_prefetch"
        else None
    )
    pending_rollout: RolloutResult | None = None
    if async_pipeline is not None:
        initial_examples = examples_for_step(examples, start_step, config.prompts_per_step)
        async_pipeline.submit(
            _rollout_request(
                config,
                step_index=start_step,
                prompts=[example.prompt for example in initial_examples],
                policy_version=policy_manager.state.policy_version,
                cache_salt=policy_manager.state.cache_salt,
            )
        )

    for step_index in range(start_step, config.max_steps):
        step_started = time.perf_counter()
        step_number = step_index + 1
        selected = examples_for_step(examples, step_index, config.prompts_per_step)
        prompts = [example.prompt for example in selected]
        trainer_policy_version = policy_manager.state.policy_version
        if async_pipeline is not None:
            if pending_rollout is None:
                rollout_result, rollout_wait_s = async_pipeline.take()
            else:
                rollout_result = pending_rollout
                pending_rollout = None
                rollout_wait_s = 0.0
            if rollout_result.request.step != step_number:
                raise RuntimeError(
                    f"prefetched rollout step {rollout_result.request.step} != {step_number}"
                )
            if list(rollout_result.request.prompts) != prompts:
                raise RuntimeError("prefetched rollout prompts do not match the scheduled dataset slice")
            rollouts = list(rollout_result.rollouts)
            rollout_wall_s = rollout_result.rollout_wall_s
            rollout_queue_wait_s = rollout_result.queue_wait_s
            generation_policy_version = rollout_result.request.policy_version
            generation_cache_salt = rollout_result.request.cache_salt
        else:
            request = _rollout_request(
                config,
                step_index=step_index,
                prompts=prompts,
                policy_version=trainer_policy_version,
                cache_salt=policy_manager.state.cache_salt,
            )
            rollout_submitted = time.perf_counter()
            rollout_started = time.perf_counter()
            rollouts = backend.generate(
                prompts,
                num_generations=request.num_generations,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                seed=request.seed,
                cache_salt=request.cache_salt,
            )
            rollout_completed = time.perf_counter()
            rollout_wall_s = rollout_completed - rollout_started
            rollout_queue_wait_s = rollout_started - rollout_submitted
            rollout_wait_s = rollout_completed - rollout_submitted
            generation_policy_version = request.policy_version
            generation_cache_salt = request.cache_salt
        policy_lag = trainer_policy_version - generation_policy_version
        if policy_lag < 0 or policy_lag > config.max_policy_lag:
            raise RuntimeError(
                f"policy lag {policy_lag} outside [0, {config.max_policy_lag}] at step {step_number}"
            )
        trainer_work_started = time.perf_counter()
        next_step = step_index + 1
        if async_pipeline is not None and next_step < config.max_steps:
            next_examples = examples_for_step(examples, next_step, config.prompts_per_step)
            async_pipeline.submit(
                _rollout_request(
                    config,
                    step_index=next_step,
                    prompts=[example.prompt for example in next_examples],
                    policy_version=trainer_policy_version,
                    cache_salt=policy_manager.state.cache_salt,
                )
            )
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
                    "policy_version": generation_policy_version,
                    "trainer_policy_version": trainer_policy_version,
                    "policy_lag": policy_lag,
                    "cache_salt": generation_cache_salt,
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
            completion_token_ids=[rollout.token_ids for rollout in rollouts],
        )
        with torch.no_grad():
            with LoRAEnabled(model, False):
                reference_log_probs = _token_log_probs(model, batch) if config.beta else None

        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        update_started = time.perf_counter()
        current_log_probs = _token_log_probs(model, batch)
        if config.rollout_backend == "vllm":
            old_log_probs = _behavior_log_probs(rollouts, completion_mask, current_log_probs)
            behavior_log_probs_source = "vllm_generation_response"
        else:
            old_log_probs = current_log_probs.detach()
            behavior_log_probs_source = "current_transformers_policy"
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
        trainer_work_completed = time.perf_counter()

        prefetch_audit: dict[str, Any] | None = None
        if async_pipeline is not None and next_step < config.max_steps:
            # Generation must finish before the receiver is paused and its
            # weights mutate. The completed result is consumed next iteration.
            pending_rollout, prefetch_drain_wait_s = async_pipeline.take()
            overlap_s = max(
                0.0,
                min(pending_rollout.completed_at, trainer_work_completed)
                - max(pending_rollout.started_at, trainer_work_started),
            )
            prefetch_audit = {
                "step": pending_rollout.request.step,
                "generation_policy_version": pending_rollout.request.policy_version,
                "queue_wait_s": pending_rollout.queue_wait_s,
                "rollout_wall_s": pending_rollout.rollout_wall_s,
                "drain_wait_s": prefetch_drain_wait_s,
                "trainer_work_s": trainer_work_completed - trainer_work_started,
                "rollout_trainer_overlap_s": overlap_s,
            }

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
                new_policy = policy_manager.commit(
                    candidate_policy,
                    observed_weight_hash=receiver_hash["sha256"],
                )
                if config.sleep_level:
                    tags = ("kv_cache",) if config.partial_wake else ()
                    lifecycle_metrics["wake_kv_s"] = control.wake(tags)
                lifecycle.transition(EngineLifecycle.READY)
                lifecycle_metrics["resume_s"] = control.resume()
            else:
                new_policy = policy_manager.commit(
                    candidate_policy,
                    observed_weight_hash=expected_receiver["sha256"],
                )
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
        exact_answer_rate = sum(item.get("exact_answer", 0.0) for item in components) / len(
            components
        )
        record = {
            "step": step_number,
            "grpo_loss_backend": config.grpo_loss_backend,
            "rollout_schedule": config.rollout_schedule,
            "generation_policy_version": generation_policy_version,
            "trainer_policy_version": trainer_policy_version,
            "policy_lag": policy_lag,
            "generation_cache_salt": generation_cache_salt,
            "behavior_log_probs_source": behavior_log_probs_source,
            "loss": float(loss.detach().cpu()),
            "loss_metrics": {name: float(value.cpu()) for name, value in loss_metrics.items()},
            "reward_mean": float(reward_tensor.mean().cpu()),
            "reward_std": float(reward_tensor.std(unbiased=False).cpu()),
            "reward_min": float(reward_tensor.min().cpu()),
            "reward_max": float(reward_tensor.max().cpu()),
            "exact_answer_rate": exact_answer_rate,
            "rewards": rewards,
            "reward_components": components,
            "advantage_group_means": algorithm.compute_advantages(reward_tensor).mean(dim=1).cpu().tolist(),
            "rollout_wall_s": rollout_wall_s,
            "rollout_queue_wait_s": rollout_queue_wait_s,
            "rollout_consumer_wait_s": rollout_wait_s,
            "rollout_tokens": sum(completion_lengths),
            "rollout_tokens_per_s": sum(completion_lengths) / rollout_wall_s,
            "update_s": update_s,
            "prefetch": prefetch_audit,
            "adapter_hash": adapter_hash,
            "expected_receiver_hash": expected_receiver,
            "receiver_hash": receiver_hash,
            "sync": sync_metrics,
            "lifecycle": lifecycle_metrics,
            "policy": new_policy.to_dict(),
            "probe": probe_after,
            "step_wall_s": time.perf_counter() - step_started,
        }
        step_records.append(record)
        print(
            f"{config.name} step={step_number} loss={record['loss']:.6f} "
            f"reward={record['reward_mean']:.4f} lag={policy_lag} "
            f"rollout_tok/s={record['rollout_tokens_per_s']:.2f}",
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

    if async_pipeline is not None:
        async_pipeline.close()

    training_wall_s = time.perf_counter() - training_started
    total_rollout_tokens = sum(record["rollout_tokens"] for record in step_records)
    total_overlap_s = sum(
        record["prefetch"]["rollout_trainer_overlap_s"]
        for record in step_records
        if record["prefetch"] is not None
    )

    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(Path.cwd()),
        "name": config.name,
        "config": config.to_dict(),
        "placement": config.placement,
        "rollout_backend": config.rollout_backend,
        "rollout_schedule": config.rollout_schedule,
        "max_policy_lag": config.max_policy_lag,
        "max_observed_policy_lag": max(record["policy_lag"] for record in step_records),
        "policy_lag_sequence": [record["policy_lag"] for record in step_records],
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
        "training_wall_s": training_wall_s,
        "optimizer_steps_per_s": len(step_records) / training_wall_s,
        "rollout_tokens_per_training_wall_s": total_rollout_tokens / training_wall_s,
        "exact_answer_rate": sum(record["exact_answer_rate"] for record in step_records)
        / len(step_records),
        "reward_mean": sum(record["reward_mean"] for record in step_records) / len(step_records),
        "rollout_trainer_overlap_s": total_overlap_s,
        "rollout_consumer_wait_s": sum(
            record["rollout_consumer_wait_s"] for record in step_records
        ),
        "prefetch_drain_wait_s": sum(
            record["prefetch"]["drain_wait_s"]
            for record in step_records
            if record["prefetch"] is not None
        ),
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
            "triton": (
                importlib.metadata.version("triton")
                if config.grpo_loss_backend == "triton"
                else None
            ),
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
        },
    }
    config.result_dir.mkdir(parents=True, exist_ok=True)
    result_path = config.result_dir / f"{config.name}-start{start_step:06d}-end{config.max_steps:06d}.json"
    result["result_path"] = str(result_path)
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result
