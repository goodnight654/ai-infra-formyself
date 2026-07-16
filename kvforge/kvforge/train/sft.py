"""Single-GPU and FSDP2 supervised fine-tuning with resume and profiling."""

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
import torch.distributed as dist

from kvforge.train.checkpoint import load_checkpoint, save_checkpoint
from kvforge.train.config import TrainConfig
from kvforge.train.data import build_batch, load_sft_examples
from kvforge.train.fsdp_engine import DistributedContext, apply_ddp, apply_fsdp2
from kvforge.train.lora import (
    inject_lora,
    logical_parameter_name,
    trainable_parameter_hash,
)
from kvforge.train.profiler import TrainingProfiler


def _git_commit(start: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=start,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _timed_cuda(call: Any) -> tuple[Any, float]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    value = call()
    torch.cuda.synchronize()
    return value, time.perf_counter() - started


def _evaluate_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    bf16: bool,
    context: DistributedContext,
) -> float:
    model.eval()
    with torch.no_grad(), torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=bf16,
    ):
        loss = model(**batch, use_cache=False).loss
    value = context.mean(float(loss.detach().float().item()))
    model.train()
    return value


def _gather_rank_objects(value: dict[str, Any], context: DistributedContext) -> list[dict[str, Any]]:
    if context.world_size == 1:
        return [value]
    output: list[dict[str, Any] | None] = [None] * context.world_size
    dist.all_gather_object(output, value)
    return [item for item in output if item is not None]


def _compile_numerical_probe(
    compiled_model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    bf16: bool,
) -> dict[str, Any]:
    """Warm the compiled graph and compare its loss/gradients to eager."""

    original_model = getattr(compiled_model, "_orig_mod", None)
    if original_model is None:
        raise RuntimeError("compiled model does not expose _orig_mod")

    def run(model: torch.nn.Module) -> tuple[float, dict[str, torch.Tensor], float]:
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=bf16,
        ):
            loss = model(**batch, use_cache=False).loss
        loss.backward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        gradients = {
            logical_parameter_name(name): parameter.grad.detach().float().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and parameter.grad is not None
        }
        return float(loss.detach().float().item()), gradients, elapsed

    eager_loss, eager_gradients, eager_s = run(original_model)
    compiled_loss, compiled_gradients, compiled_s = run(compiled_model)
    original_model.zero_grad(set_to_none=True)
    if set(eager_gradients) != set(compiled_gradients):
        raise RuntimeError("eager and compiled trainable gradient names differ")
    differences = [
        (eager_gradients[name] - compiled_gradients[name]).reshape(-1)
        for name in eager_gradients
    ]
    eager_values = [eager_gradients[name].reshape(-1) for name in eager_gradients]
    difference_vector = torch.cat(differences)
    eager_vector = torch.cat(eager_values)
    gradient_l2_relative_error = float(
        difference_vector.norm().item() / max(eager_vector.norm().item(), 1e-12)
    )
    return {
        "eager_loss": eager_loss,
        "compiled_loss": compiled_loss,
        "absolute_loss_error": abs(eager_loss - compiled_loss),
        "relative_loss_error": abs(eager_loss - compiled_loss)
        / max(abs(eager_loss), 1e-12),
        "max_absolute_gradient_error": float(difference_vector.abs().max().item()),
        "gradient_l2_relative_error": gradient_l2_relative_error,
        "trainable_gradient_tensor_count": len(eager_gradients),
        "eager_probe_s": eager_s,
        "compile_warmup_s": compiled_s,
    }


def run_sft(
    config: TrainConfig,
    *,
    resume_from: Path | None = None,
    max_steps_override: int | None = None,
) -> dict[str, Any]:
    run_started_monotonic_s = time.perf_counter()
    if max_steps_override is not None:
        if max_steps_override <= 0:
            raise ValueError("max_steps_override must be positive")
        config = replace(config, max_steps=max_steps_override)
    if config.mode in {"ddp", "fsdp2"} and config.nccl_p2p_disable:
        os.environ["NCCL_P2P_DISABLE"] = "1"
    context = DistributedContext.create(config.mode)
    try:
        _seed_everything(config.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(context.device)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            config.tokenizer_path,
            local_files_only=True,
        )
        model_load_started = time.perf_counter()
        if config.qlora_enabled:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    "QLoRA requires transformers BitsAndBytesConfig and bitsandbytes"
                ) from exc
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=config.qlora_quant_type,
                bnb_4bit_use_double_quant=config.qlora_double_quant,
                bnb_4bit_compute_dtype=torch.bfloat16 if config.bf16 else torch.float32,
            )
            model = AutoModelForCausalLM.from_pretrained(
                config.model_path,
                local_files_only=True,
                dtype=torch.bfloat16 if config.bf16 else torch.float32,
                quantization_config=quantization_config,
                device_map={"": context.local_rank},
                attn_implementation=config.attention_implementation,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                config.model_path,
                local_files_only=True,
                dtype=torch.bfloat16 if config.bf16 else torch.float32,
                attn_implementation=config.attention_implementation,
            )
        model_load_s = time.perf_counter() - model_load_started
        model.config.use_cache = False
        if config.activation_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if config.lora_enabled:
            lora_report = inject_lora(
                model,
                targets=config.lora_targets,
                rank=config.lora_rank,
                alpha=config.lora_alpha,
                dropout=config.lora_dropout,
            ).to_dict()
        else:
            for parameter in model.parameters():
                parameter.requires_grad = True
            total = sum(parameter.numel() for parameter in model.parameters())
            lora_report = {
                "replaced_modules": [],
                "total_parameters": total,
                "trainable_parameters": total,
                "trainable_fraction": 1.0,
            }
        if not config.qlora_enabled:
            model.to(context.device)
        fsdp_report = apply_fsdp2(model, context, config.bf16)
        model, ddp_report = apply_ddp(model, context)
        compile_report: dict[str, Any] = {
            "enabled": False,
            "backend": None,
            "mode": None,
            "dynamic": None,
            "wrap_time_s": 0.0,
        }
        if config.torch_compile_enabled:
            compile_started = time.perf_counter()
            model = torch.compile(
                model,
                backend=config.torch_compile_backend,
                mode=config.torch_compile_mode,
                dynamic=config.torch_compile_dynamic,
                fullgraph=False,
            )
            compile_report = {
                "enabled": True,
                "backend": config.torch_compile_backend,
                "mode": config.torch_compile_mode,
                "dynamic": config.torch_compile_dynamic,
                "wrap_time_s": time.perf_counter() - compile_started,
                "first_step_includes_lazy_compilation": False,
            }
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError("no trainable parameters")
        qlora_runtime: dict[str, Any] = {
            "enabled": config.qlora_enabled,
            "weight_bits": 4 if config.qlora_enabled else None,
            "quant_type": config.qlora_quant_type if config.qlora_enabled else None,
            "double_quant": config.qlora_double_quant if config.qlora_enabled else None,
            "compute_dtype": (
                "bfloat16"
                if config.qlora_enabled and config.bf16
                else "float32"
                if config.qlora_enabled
                else None
            ),
            "linear4bit_module_count": 0,
            "bitsandbytes_version": None,
            "frozen_parameter_storage_bytes": None,
        }
        if config.qlora_enabled:
            import bitsandbytes as bnb

            qlora_runtime.update(
                {
                    "linear4bit_module_count": sum(
                        isinstance(module, bnb.nn.Linear4bit)
                        for module in model.modules()
                    ),
                    "bitsandbytes_version": bnb.__version__,
                    "frozen_parameter_storage_bytes": sum(
                        parameter.numel() * parameter.element_size()
                        for parameter in model.parameters()
                        if not parameter.requires_grad
                    ),
                }
            )
            if not qlora_runtime["linear4bit_module_count"]:
                raise RuntimeError(
                    "QLoRA requested but no bitsandbytes Linear4bit modules loaded"
                )
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            fused=config.fused_adamw,
        )
        examples = load_sft_examples(config.dataset_path)
        start_step = 0
        resume_audit: dict[str, Any] | None = None
        if resume_from is not None:
            resume_audit = load_checkpoint(
                path=resume_from,
                model=model,
                optimizer=optimizer,
                context=context,
                adapter_only_native=config.qlora_enabled,
            )
            if not resume_audit["hash_match"]:
                raise RuntimeError("checkpoint trainable parameter hash mismatch")
            start_step = int(resume_audit["step"])
        if start_step >= config.max_steps:
            raise ValueError(
                f"checkpoint step {start_step} is not below target {config.max_steps}"
            )

        initial_batch, _, _ = build_batch(
            examples,
            tokenizer,
            step=start_step,
            micro_step=0,
            batch_size=config.batch_size_per_rank,
            max_seq_len=config.max_seq_len,
            rank=context.rank,
            world_size=context.world_size,
            replicate_data=config.replicate_data_for_correctness,
            device=context.device,
        )
        if config.torch_compile_enabled:
            numerical_probe = _compile_numerical_probe(
                model,
                initial_batch,
                bf16=config.bf16,
            )
            compile_report["numerical_probe"] = numerical_probe
            initial_loss = context.mean(float(numerical_probe["compiled_loss"]))
        else:
            initial_loss = _evaluate_loss(
                model,
                initial_batch,
                bf16=config.bf16,
                context=context,
            )
        initial_hash = trainable_parameter_hash(model)
        context.barrier()

        invocation_name = f"{config.name}-start{start_step:06d}-end{config.max_steps:06d}"
        invocation_dir = config.output_dir / config.name / invocation_name
        invocation_dir.mkdir(parents=True, exist_ok=True)
        profiler = TrainingProfiler(
            enabled=config.profiler_enabled,
            active_steps=min(config.profiler_steps, config.max_steps - start_step),
            trace_dir=invocation_dir / "profiler",
            rank=context.rank,
        )
        profiler.start()
        steps: list[dict[str, Any]] = []
        training_started = time.perf_counter()
        total_compute_tokens = 0
        total_unique_tokens = 0
        last_checkpoint: dict[str, Any] | None = None
        for step in range(start_step, config.max_steps):
            step_started_monotonic_s = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            local_tokens = 0
            unique_rank_tokens = 0
            forward_s = 0.0
            backward_s = 0.0
            for micro_step in range(config.gradient_accumulation_steps):
                batch, batch_local_tokens, _ = build_batch(
                    examples,
                    tokenizer,
                    step=step,
                    micro_step=micro_step,
                    batch_size=config.batch_size_per_rank,
                    max_seq_len=config.max_seq_len,
                    rank=context.rank,
                    world_size=context.world_size,
                    replicate_data=config.replicate_data_for_correctness,
                    device=context.device,
                )
                local_tokens += batch_local_tokens
                if not config.replicate_data_for_correctness or context.rank == 0:
                    unique_rank_tokens += batch_local_tokens

                def forward() -> torch.Tensor:
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=config.bf16,
                    ):
                        return model(**batch, use_cache=False).loss / config.gradient_accumulation_steps

                loss, elapsed = _timed_cuda(forward)
                forward_s += elapsed
                loss_sum += float(loss.detach().float().item())
                _, elapsed = _timed_cuda(loss.backward)
                backward_s += elapsed

            def optimizer_step() -> None:
                torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
                optimizer.step()

            _, optimizer_s = _timed_cuda(optimizer_step)
            step_loss = context.mean(loss_sum)
            compute_tokens = context.total_int(local_tokens)
            unique_tokens = context.total_int(unique_rank_tokens)
            total_compute_tokens += compute_tokens
            total_unique_tokens += unique_tokens
            averaged_forward_s = context.mean(forward_s)
            averaged_backward_s = context.mean(backward_s)
            averaged_optimizer_s = context.mean(optimizer_s)
            step_time_s = averaged_forward_s + averaged_backward_s + averaged_optimizer_s
            step_record = {
                "step": step + 1,
                "step_started_monotonic_s": step_started_monotonic_s,
                "step_completed_monotonic_s": time.perf_counter(),
                "training_offset_start_s": step_started_monotonic_s - training_started,
                "loss": step_loss,
                "forward_s": averaged_forward_s,
                "backward_s": averaged_backward_s,
                "optimizer_s": averaged_optimizer_s,
                "step_time_s": step_time_s,
                "compute_tokens": compute_tokens,
                "unique_tokens": unique_tokens,
                "compute_tokens_per_s": compute_tokens / step_time_s,
                "unique_tokens_per_s": unique_tokens / step_time_s,
            }
            step_record["training_offset_end_s"] = (
                step_record["step_completed_monotonic_s"] - training_started
            )
            if context.is_primary:
                steps.append(step_record)
                print(
                    f"{config.name} step={step + 1} loss={step_loss:.6f} "
                    f"unique_tok/s={step_record['unique_tokens_per_s']:.2f}",
                    flush=True,
                )
            profiler.step()
            if (step + 1) % config.save_every_steps == 0 or step + 1 == config.max_steps:
                checkpoint_path = config.output_dir / config.name / f"step-{step + 1:06d}"
                last_checkpoint = save_checkpoint(
                    path=checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    step=step + 1,
                    context=context,
                    extra={"config_name": config.name},
                    adapter_only_native=config.qlora_enabled,
                )
                last_checkpoint["path"] = str(checkpoint_path)

        training_wall_s = time.perf_counter() - training_started
        profiler_summary = profiler.stop()
        final_hash = trainable_parameter_hash(model)
        rank_hash_records = _gather_rank_objects(
            {"rank": context.rank, "trainable_parameter_hash": final_hash},
            context,
        )
        rank_hash_match = len(
            {item["trainable_parameter_hash"] for item in rank_hash_records}
        ) == 1
        rank_runtime = {
            "rank": context.rank,
            "device": str(context.device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(context.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(context.device),
            "profiler": profiler_summary,
        }
        rank_runtimes = _gather_rank_objects(rank_runtime, context)
        context.barrier()

        result = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_started_monotonic_s": run_started_monotonic_s,
            "training_started_monotonic_s": training_started,
            "training_completed_monotonic_s": training_started + training_wall_s,
            "git_commit": _git_commit(Path.cwd()) if context.is_primary else "",
            "name": config.name,
            "invocation_name": invocation_name,
            "config": config.to_dict(),
            "mode": config.mode,
            "world_size": context.world_size,
            "start_step": start_step,
            "target_step": config.max_steps,
            "resume_from": str(resume_from) if resume_from else None,
            "resume_audit": resume_audit,
            "initial_loss": initial_loss,
            "initial_trainable_parameter_hash": initial_hash,
            "final_trainable_parameter_hash": final_hash,
            "steps": steps,
            "training_wall_s": training_wall_s,
            "total_compute_tokens": total_compute_tokens,
            "total_unique_tokens": total_unique_tokens,
            "compute_tokens_per_s": total_compute_tokens / training_wall_s,
            "unique_tokens_per_s": total_unique_tokens / training_wall_s,
            "peak_allocated_bytes": max(
                int(item["peak_allocated_bytes"]) for item in rank_runtimes
            ),
            "peak_reserved_bytes": max(
                int(item["peak_reserved_bytes"]) for item in rank_runtimes
            ),
            "rank_runtimes": rank_runtimes,
            "lora": lora_report,
            "qlora": qlora_runtime,
            "fsdp2": fsdp_report,
            "ddp": ddp_report,
            "torch_compile": compile_report,
            "model_load_s": model_load_s,
            "rank_trainable_parameter_hashes": rank_hash_records,
            "rank_trainable_parameter_hash_match": rank_hash_match,
            "activation_checkpointing": config.activation_checkpointing,
            "checkpoint": last_checkpoint,
            "environment": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "nccl": torch.cuda.nccl.version(),
                "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
            },
        }
        if context.is_primary:
            config.result_dir.mkdir(parents=True, exist_ok=True)
            result_path = config.result_dir / f"{invocation_name}.json"
            result["result_path"] = str(result_path)
            result_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return result
        return {"rank": context.rank, "status": "complete"}
    finally:
        context.close()
