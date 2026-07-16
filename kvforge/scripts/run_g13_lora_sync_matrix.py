#!/usr/bin/env python3
"""Run G13 native LoRA-adapter sync versus dense full-weight sync."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvforge.rl.lora_sync import (
    export_peft_adapter,
    vllm_receiver_adapter_hash,
)
from kvforge.rl.rollout_manager import _json_request
from kvforge.rl.weight_sync import (
    VLLMControlClient,
    WeightSynchronizer,
    merged_hf_state,
    parameter_hash,
    vllm_canonical_state,
)
from kvforge.runtime.config import RuntimeConfig, load_runtime_config
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http
from kvforge.train.lora import LoRALinear, inject_lora


DEFAULT_CONFIG = Path("configs/rl/qwen_g13_lora_sync.yaml")
DEFAULT_ARTIFACT = Path("artifacts/g13_lora_sync_matrix.json")
DEFAULT_RAW_ROOT = Path("benchmarks/raw/g13_lora_sync")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _resolve(path: str | Path, base: Path) -> Path:
    candidate = Path(os.path.expandvars(os.path.expanduser(str(path))))
    return (base / candidate if not candidate.is_absolute() else candidate).absolute()


def _load_experiment(path: Path) -> dict[str, Any]:
    path = path.absolute()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("experiment"), dict):
        raise ValueError("G13 config requires model and experiment mappings")
    base = path.parent
    model = dict(data.get("model") or {})
    experiment = dict(data["experiment"])
    model["path"] = _resolve(model["path"], base)
    model["tokenizer_path"] = _resolve(model.get("tokenizer_path", model["path"]), base)
    for key in ("adapter_server_config", "full_server_config"):
        experiment[key] = _resolve(experiment[key], base)
    return {"name": str(data.get("name") or path.stem), "model": model, "experiment": experiment}


def _persist(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _gpu_snapshot() -> dict[str, Any]:
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    queries = {
        "gpus": [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        "compute_processes": [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory,process_name",
            "--format=csv,noheader,nounits",
        ],
    }
    output: dict[str, Any] = {}
    for name, command in queries.items():
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        output[name] = {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
    return output


def _runtime_provenance() -> dict[str, Any]:
    import torch
    import transformers
    import vllm

    return {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vllm": vllm.__version__,
        "transformers": transformers.__version__,
        "safetensors": __import__("safetensors").__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _source_provenance() -> list[dict[str, Any]]:
    paths = (
        "kvforge/rl/lora_sync.py",
        "kvforge/rl/weight_sync.py",
        "kvforge/rl/vllm_worker_extension.py",
        "kvforge/serve/vllm_engine.py",
        "scripts/run_g13_lora_sync_matrix.py",
    )
    return [{"path": path, "sha256": _sha256(ROOT / path)} for path in paths]


def _prepare_model(config: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM

    experiment = config["experiment"]
    torch.manual_seed(int(experiment["seed"]))
    torch.cuda.set_device(0)
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["path"],
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    load_cpu_s = time.perf_counter() - started
    report = inject_lora(
        model,
        targets=tuple(experiment["lora_targets"]),
        rank=int(experiment["lora_rank"]),
        alpha=float(experiment["lora_alpha"]),
        dropout=0.0,
    ).to_dict()
    transfer_started = time.perf_counter()
    model.to(torch.device("cuda", 0))
    torch.cuda.synchronize()
    load_gpu_s = time.perf_counter() - transfer_started
    model.eval()
    return model, {
        "cpu_load_s": load_cpu_s,
        "gpu_transfer_s": load_gpu_s,
        "lora": report,
        "device": str(next(model.parameters()).device),
    }


def _install_deterministic_update(model: Any, seed: int) -> dict[str, Any]:
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    module_count = 0
    source_l2_sq = 0.0
    with torch.no_grad():
        for _, module in sorted(model.named_modules()):
            if not isinstance(module, LoRALinear):
                continue
            a = torch.randn(module.lora_A.shape, generator=generator, dtype=torch.float32) * 0.01
            b = torch.randn(module.lora_B.shape, generator=generator, dtype=torch.float32) * 0.01
            module.lora_A.copy_(a.to(module.lora_A.device))
            module.lora_B.copy_(b.to(module.lora_B.device))
            source_l2_sq += float(a.square().sum() + b.square().sum())
            module_count += 1
    return {"module_count": module_count, "source_parameter_l2": math.sqrt(source_l2_sq)}


def _offline_merge_audit(model: Any) -> dict[str, Any]:
    import torch

    rows: list[dict[str, Any]] = []
    worst = 0.0
    exact = True
    nonzero_updates = 0
    with torch.no_grad():
        for name, module in sorted(model.named_modules()):
            if not isinstance(module, LoRALinear):
                continue
            direct = (
                module.base.weight.float()
                + module.lora_B.float() @ module.lora_A.float() * module.scaling
            ).to(module.base.weight.dtype)
            merged = module.merged_weight()
            error = float((direct - merged).abs().max().cpu())
            update_norm = float(
                ((module.lora_B.float() @ module.lora_A.float()) * module.scaling)
                .norm()
                .cpu()
            )
            worst = max(worst, error)
            exact = exact and torch.equal(direct, merged)
            nonzero_updates += int(update_norm > 0)
            rows.append(
                {
                    "module": name,
                    "max_abs_error": error,
                    "update_l2": update_norm,
                    "exact_after_base_dtype_cast": torch.equal(direct, merged),
                }
            )
    return {
        "modules": len(rows),
        "nonzero_update_modules": nonzero_updates,
        "max_abs_error": worst,
        "all_exact_after_base_dtype_cast": exact,
        "rows": rows,
    }


def _quality_probe(
    *,
    base_url: str,
    model_name: str,
    prompts: list[str],
    max_tokens: int,
    seed: int,
    timeout: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts):
        body, elapsed = _json_request(
            "POST",
            f"{base_url}/v1/completions",
            {
                "model": model_name,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "seed": seed + index,
                "logprobs": 1,
                "return_token_ids": True,
                "cache_salt": f"g13-quality-{seed}-{index}",
            },
            timeout,
        )
        choice = body["choices"][0]
        logprobs = choice.get("logprobs") or {}
        rows.append(
            {
                "prompt_index": index,
                "prompt": prompt,
                "text": choice["text"],
                "token_ids": choice.get("token_ids") or [],
                "token_logprobs": logprobs.get("token_logprobs") or [],
                "latency_s": elapsed,
            }
        )
    return rows


def _server_log_source(config: RuntimeConfig) -> Path:
    return config.serve.log_dir / f"{config.name}-{config.serve.parallel_mode}.log"


def _worker(
    *,
    config_path: Path,
    variant: str,
    repeat: int,
    run_dir: Path,
) -> int:
    import torch

    config = _load_experiment(config_path)
    experiment = config["experiment"]
    server_path = Path(experiment[f"{variant}_server_config"])
    server_config = load_runtime_config(server_path)
    run_dir.mkdir(parents=True, exist_ok=False)
    record_path = run_dir / "record.json"
    base_url = f"http://{server_config.serve.host}:{server_config.serve.port}"
    engine_source = _server_log_source(server_config)
    engine_source.unlink(missing_ok=True)
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment["PYTHONPATH"] = str(ROOT)
    environment["NCCL_P2P_DISABLE"] = "1"
    supervisor = ManagedProcess(
        name=f"g13-{variant}-r{repeat:02d}",
        command=[
            sys.executable,
            "-m",
            "kvforge.cli.main",
            "serve",
            "--config",
            str(server_path),
        ],
        environment=environment,
        log_path=run_dir / "supervisor.log",
    )
    synchronizer: WeightSynchronizer | None = None
    model: Any = None
    record: dict[str, Any] = {
        "variant": variant,
        "repeat": repeat,
        "status": "running",
        "pass": False,
        "git_commit": _git("rev-parse", "HEAD"),
        "config_path": str(config_path),
        "server_config_path": str(server_path),
        "server_config": server_config.to_dict(),
        "runtime": _runtime_provenance(),
        "implementation_sources": _source_provenance(),
        "gpu_before": _gpu_snapshot(),
    }
    _persist(record_path, record)
    failures: list[str] = []
    try:
        startup = time.perf_counter()
        supervisor.start()
        wait_for_http(
            f"{base_url}/health",
            [supervisor],
            timeout_sec=float(experiment["server_timeout_sec"]),
        )
        record["server_startup_s"] = time.perf_counter() - startup
        model, record["trainer_model"] = _prepare_model(config)
        _persist(record_path, record)

        initial_expected_full = parameter_hash(vllm_canonical_state(model).items())
        adapter_root = run_dir / "adapters"
        v0 = export_peft_adapter(
            model,
            adapter_root / "version-000",
            base_model_name_or_path=str(config["model"]["path"]),
        )
        expected_adapter_v0 = vllm_receiver_adapter_hash(
            model, dtype=str(experiment["receiver_lora_dtype"])
        )
        record["zero_adapter_export"] = v0.to_dict()
        record["expected_zero_adapter_hash"] = expected_adapter_v0

        control = VLLMControlClient(
            base_url, timeout=float(experiment["request_timeout_sec"])
        )
        if variant == "adapter":
            initial_load = control.load_lora_adapter(
                name=str(experiment["lora_name"]),
                path=str(v0.directory),
                load_inplace=False,
            )
            initial_receiver = control.lora_hash(
                int(experiment["fresh_server_adapter_id"])
            )
            record["initial_adapter_load"] = initial_load
            record["initial_receiver_hash"] = initial_receiver
            if initial_receiver["sha256"] != expected_adapter_v0["sha256"]:
                failures.append("zero_adapter_receiver_hash_mismatch")
        else:
            initial_receiver = control.receiver_hash()
            record["initial_receiver_hash"] = initial_receiver
            record["expected_initial_receiver_hash"] = initial_expected_full
            if initial_receiver["sha256"] != initial_expected_full["sha256"]:
                failures.append("fresh_base_receiver_hash_mismatch")

        record["deterministic_update"] = _install_deterministic_update(
            model, int(experiment["seed"])
        )
        record["offline_merge"] = _offline_merge_audit(model)
        if (
            record["offline_merge"]["max_abs_error"]
            > float(experiment["offline_merge_max_abs_error"])
        ):
            failures.append("offline_merge_error_above_tolerance")
        if record["offline_merge"]["nonzero_update_modules"] != record["offline_merge"]["modules"]:
            failures.append("one_or_more_adapter_updates_are_zero")
        _persist(record_path, record)

        if variant == "adapter":
            export_started = time.perf_counter()
            v1 = export_peft_adapter(
                model,
                adapter_root / "version-001",
                base_model_name_or_path=str(config["model"]["path"]),
            )
            export_s = time.perf_counter() - export_started
            load_started = time.perf_counter()
            load_result = control.load_lora_adapter(
                name=str(experiment["lora_name"]),
                path=str(v1.directory),
                load_inplace=True,
            )
            load_wall_s = time.perf_counter() - load_started
            expected_receiver = vllm_receiver_adapter_hash(
                model, dtype=str(experiment["receiver_lora_dtype"])
            )
            receiver = control.lora_hash(int(experiment["fresh_server_adapter_id"]))
            record["payload"] = {
                "logical_tensor_bytes": v1.tensor_payload_bytes,
                "serialized_tensor_file_bytes": v1.serialized_tensor_file_bytes,
                "config_file_bytes": v1.config_file_bytes,
                "total_file_bytes": v1.total_file_bytes,
                "tensor_count": v1.tensor_count,
                "transport": "shared_filesystem_peft_directory",
            }
            record["sync"] = {
                "export_s": export_s,
                "receiver_load_http_s": load_result["elapsed_s"],
                "receiver_load_wall_s": load_wall_s,
                "operational_total_s": export_s + load_wall_s,
                "initial_load_excluded": True,
                "receiver_hash_excluded": True,
            }
            record["load_response"] = load_result["response"]
            served_name = str(experiment["lora_name"])
        else:
            materialize_started = time.perf_counter()
            weights = merged_hf_state(model)
            torch.cuda.synchronize()
            materialize_s = time.perf_counter() - materialize_started
            expected_receiver = parameter_hash(vllm_canonical_state(model).items())
            payload_hash = parameter_hash(weights.items())
            synchronizer = WeightSynchronizer(
                control,
                "nccl",
                packed=True,
                buffer_mib=64,
                nccl_master_port=int(experiment["full_nccl_master_port_base"]) + repeat,
            )
            init_s = synchronizer.initialize()
            send_metrics = synchronizer.send(weights)
            receiver = control.receiver_hash()
            protocol_s = sum(
                float(send_metrics[key]) for key in ("start_s", "transfer_s", "finish_s")
            )
            record["payload"] = {
                "logical_tensor_bytes": payload_hash["bytes"],
                "serialized_tensor_file_bytes": None,
                "config_file_bytes": 0,
                "total_file_bytes": payload_hash["bytes"],
                "tensor_count": payload_hash["parameter_tensors"],
                "transport": "dense_checkpoint_format_nccl_broadcast",
            }
            record["sync"] = {
                "materialize_merged_weights_s": materialize_s,
                "nccl_init_s": init_s,
                "nccl_init_excluded": True,
                **send_metrics,
                "protocol_total_s": protocol_s,
                "operational_total_s": materialize_s + protocol_s,
                "receiver_hash_excluded": True,
            }
            served_name = server_config.model.served_name

        record["expected_receiver_hash"] = expected_receiver
        record["receiver_hash"] = receiver
        if receiver["sha256"] != expected_receiver["sha256"]:
            failures.append("updated_receiver_hash_mismatch")
        if receiver["bytes"] != expected_receiver["bytes"]:
            failures.append("updated_receiver_byte_count_mismatch")
        record["quality"] = _quality_probe(
            base_url=base_url,
            model_name=served_name,
            prompts=[str(value) for value in experiment["prompts"]],
            max_tokens=int(experiment["max_tokens"]),
            seed=int(experiment["seed"]),
            timeout=float(experiment["request_timeout_sec"]),
        )
        record["validation_failures"] = failures
        record["pass"] = not failures
        record["status"] = "ok" if record["pass"] else "failed_validation"
    except BaseException as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        failures.append("worker_exception")
        record["validation_failures"] = failures
    finally:
        if synchronizer is not None:
            try:
                synchronizer.close()
            except BaseException as exc:
                record["synchronizer_close_error"] = f"{type(exc).__name__}: {exc}"
                record["pass"] = False
        supervisor.terminate(grace_sec=30)
        time.sleep(1.0)
        if model is not None:
            del model
            torch.cuda.empty_cache()
        destination = run_dir / "engine.log"
        if engine_source.is_file():
            shutil.copy2(engine_source, destination)
            record["engine_log"] = str(destination)
            record["engine_log_sha256"] = _sha256(destination)
            engine_source.unlink(missing_ok=True)
        else:
            record["engine_log_missing"] = str(engine_source)
            record["pass"] = False
        record["gpu_after"] = _gpu_snapshot()
        _persist(record_path, record)
    return 0 if record.get("pass") else 2


def _quality_comparison(adapter: dict[str, Any], full: dict[str, Any]) -> dict[str, Any]:
    adapter_rows = adapter["quality"]
    full_rows = full["quality"]
    exact_tokens: list[bool] = []
    exact_text: list[bool] = []
    deltas: list[float] = []
    for left, right in zip(adapter_rows, full_rows):
        aligned = left["token_ids"] == right["token_ids"]
        exact_tokens.append(aligned)
        exact_text.append(left["text"] == right["text"])
        if aligned:
            pairs = zip(left["token_logprobs"], right["token_logprobs"])
            deltas.extend(
                abs(float(a) - float(b))
                for a, b in pairs
                if a is not None
                and b is not None
                and math.isfinite(float(a))
                and math.isfinite(float(b))
            )
    return {
        "prompts": len(adapter_rows),
        "token_exact_match_rate": statistics.mean(exact_tokens),
        "text_exact_match_rate": statistics.mean(exact_text),
        "aligned_token_logprob_count": len(deltas),
        "mean_absolute_logprob_delta": statistics.mean(deltas) if deltas else None,
        "max_absolute_logprob_delta": max(deltas) if deltas else None,
    }


def _aggregate(
    records: list[dict[str, Any]],
    *,
    config: dict[str, Any],
) -> dict[str, Any]:
    experiment = config["experiment"]
    repeats = int(experiment["repeats"])
    failures: list[str] = []
    pairs: list[dict[str, Any]] = []
    for repeat in range(1, repeats + 1):
        adapter = next(
            (row for row in records if row["variant"] == "adapter" and row["repeat"] == repeat),
            None,
        )
        full = next(
            (row for row in records if row["variant"] == "full" and row["repeat"] == repeat),
            None,
        )
        if adapter is None or full is None:
            failures.append(f"repeat_{repeat}_pair_missing")
            continue
        if not adapter.get("pass") or not full.get("pass"):
            failures.append(f"repeat_{repeat}_worker_failed")
            continue
        comparison = _quality_comparison(adapter, full)
        pair = {
            "repeat": repeat,
            "adapter_record": str(adapter["record_path"]),
            "full_record": str(full["record_path"]),
            "quality": comparison,
            "payload_ratio_full_over_adapter": (
                full["payload"]["logical_tensor_bytes"]
                / adapter["payload"]["logical_tensor_bytes"]
            ),
            "sync_speedup_full_over_adapter": (
                full["sync"]["operational_total_s"]
                / adapter["sync"]["operational_total_s"]
            ),
        }
        pairs.append(pair)
        if comparison["token_exact_match_rate"] < float(
            experiment["token_exact_match_required"]
        ):
            failures.append(f"repeat_{repeat}_token_mismatch")
        delta = comparison["max_absolute_logprob_delta"]
        if delta is None or delta > float(experiment["max_aligned_logprob_delta"]):
            failures.append(f"repeat_{repeat}_logprob_delta_above_tolerance")
        mean_delta = comparison["mean_absolute_logprob_delta"]
        if mean_delta is None or mean_delta > float(
            experiment["max_mean_aligned_logprob_delta"]
        ):
            failures.append(f"repeat_{repeat}_mean_logprob_delta_above_tolerance")

    variants: dict[str, Any] = {}
    for variant in ("adapter", "full"):
        rows = [row for row in records if row["variant"] == variant and row.get("pass")]
        if len(rows) != repeats:
            failures.append(f"{variant}_successful_repeat_count")
            continue
        variants[variant] = {
            "repeats": len(rows),
            "logical_tensor_bytes": [row["payload"]["logical_tensor_bytes"] for row in rows],
            "operational_total_s": [row["sync"]["operational_total_s"] for row in rows],
            "median_logical_tensor_bytes": statistics.median(
                row["payload"]["logical_tensor_bytes"] for row in rows
            ),
            "median_operational_total_s": statistics.median(
                row["sync"]["operational_total_s"] for row in rows
            ),
            "all_receiver_hashes_match": all(
                row["receiver_hash"]["sha256"] == row["expected_receiver_hash"]["sha256"]
                for row in rows
            ),
            "all_offline_merges_exact": all(
                row["offline_merge"]["all_exact_after_base_dtype_cast"] for row in rows
            ),
        }
    if set(variants) == {"adapter", "full"}:
        payload_benefit = (
            variants["adapter"]["median_logical_tensor_bytes"]
            < variants["full"]["median_logical_tensor_bytes"]
        )
        timing_benefit = (
            variants["adapter"]["median_operational_total_s"]
            < variants["full"]["median_operational_total_s"]
        )
        if not payload_benefit:
            failures.append("adapter_payload_not_smaller")
        if not timing_benefit:
            failures.append("adapter_sync_not_faster")
    else:
        payload_benefit = False
        timing_benefit = False
    return {
        "variants": variants,
        "paired_quality": pairs,
        "gates": {
            "expected_records": repeats * 2,
            "actual_records": len(records),
            "all_workers_pass": all(row.get("pass") for row in records)
            and len(records) == repeats * 2,
            "all_receiver_hashes_match": all(
                row.get("receiver_hash", {}).get("sha256")
                == row.get("expected_receiver_hash", {}).get("sha256")
                for row in records
            ),
            "all_paired_tokens_exact": len(pairs) == repeats
            and all(pair["quality"]["token_exact_match_rate"] == 1.0 for pair in pairs),
            "all_paired_logprobs_within_tolerance": len(pairs) == repeats
            and all(
                pair["quality"]["max_absolute_logprob_delta"] is not None
                and pair["quality"]["max_absolute_logprob_delta"]
                <= float(experiment["max_aligned_logprob_delta"])
                and pair["quality"]["mean_absolute_logprob_delta"] is not None
                and pair["quality"]["mean_absolute_logprob_delta"]
                <= float(experiment["max_mean_aligned_logprob_delta"])
                for pair in pairs
            ),
            "adapter_payload_smaller": payload_benefit,
            "adapter_sync_faster": timing_benefit,
        },
        "validation_failures": failures,
        "pass": not failures,
    }


def _orchestrate(args: argparse.Namespace) -> int:
    config_path = args.config.absolute()
    config = _load_experiment(config_path)
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--short")
    if status and not args.allow_dirty:
        raise RuntimeError(
            "formal G13 run requires a clean committed worktree; commit the runner/config first"
        )
    raw_root = (args.raw_root / commit[:12]).absolute()
    if raw_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"raw result directory already exists: {raw_root}")
        shutil.rmtree(raw_root)
    raw_root.mkdir(parents=True)
    runtime_python = args.runtime_python.absolute()
    records: list[dict[str, Any]] = []
    worker_runs: list[dict[str, Any]] = []
    for repeat in range(1, int(config["experiment"]["repeats"]) + 1):
        for variant in ("adapter", "full"):
            run_dir = raw_root / variant / f"repeat-{repeat:02d}"
            command = [
                str(runtime_python),
                str(Path(__file__).resolve()),
                "--config",
                str(config_path),
                "--worker",
                "--variant",
                variant,
                "--repeat",
                str(repeat),
                "--run-dir",
                str(run_dir),
            ]
            environment = os.environ.copy()
            environment.pop("LD_LIBRARY_PATH", None)
            environment["PYTHONPATH"] = str(ROOT)
            environment["CUDA_VISIBLE_DEVICES"] = "0"
            environment["NCCL_P2P_DISABLE"] = "1"
            try:
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=float(config["experiment"]["worker_timeout_sec"]),
                )
            except subprocess.TimeoutExpired as exc:
                worker_runs.append(
                    {
                        "variant": variant,
                        "repeat": repeat,
                        "command": command,
                        "returncode": None,
                        "timed_out": True,
                        "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
                        "stderr": (exc.stderr or "") if isinstance(exc.stderr, str) else "",
                    }
                )
                record_path = run_dir / "record.json"
                records.append(
                    {
                        "variant": variant,
                        "repeat": repeat,
                        "status": "worker_timeout",
                        "pass": False,
                        "record_path": str(record_path),
                    }
                )
                continue
            worker_runs.append(
                {
                    "variant": variant,
                    "repeat": repeat,
                    "command": command,
                    "returncode": completed.returncode,
                    "stdout": completed.stdout,
                    "stderr": completed.stderr,
                }
            )
            record_path = run_dir / "record.json"
            if not record_path.is_file():
                records.append(
                    {
                        "variant": variant,
                        "repeat": repeat,
                        "status": "missing_record",
                        "pass": False,
                        "record_path": str(record_path),
                    }
                )
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["record_path"] = str(record_path)
            records.append(record)

    aggregate = _aggregate(records, config=config)
    payload = {
        "schema_version": 1,
        "goal": "G13 LoRA Adapter Sync vs Full Weight Sync",
        "status": "completed" if aggregate["pass"] else "failed",
        "pass": aggregate["pass"],
        "git": {"commit": commit, "status_before_run": status, "clean_required": not args.allow_dirty},
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "config": {
            "name": config["name"],
            "model": {key: str(value) for key, value in config["model"].items()},
            "experiment": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in config["experiment"].items()
            },
        },
        "methodology": {
            "adapter": (
                "KVForge FP32 A/B exported as PEFT safetensors, then vLLM native "
                "/v1/load_lora_adapter with load_inplace=true reads the shared-filesystem directory"
            ),
            "full": (
                "KVForge LoRA merged into every HF checkpoint tensor, then vLLM dense NCCL "
                "weight-transfer broadcasts the complete checkpoint-format state"
            ),
            "timing_boundary": (
                "operational sync includes adapter export plus receiver load, or full-weight "
                "materialization plus start/transfer/finish; server startup, NCCL initialization, "
                "and post-sync hash/query verification are reported but excluded"
            ),
            "transport_caveat": (
                "adapter and full variants do not share a transport: adapter is a native shared-"
                "filesystem PEFT load, full is NCCL broadcast. The comparison is operational sync, "
                "not a network-only transport benchmark."
            ),
            "freshness": "every one of the six records starts and stops a fresh vLLM server process",
        },
        "environment_before": _gpu_snapshot(),
        "raw_root": str(raw_root),
        "worker_runs": worker_runs,
        "records": records,
        "aggregate": aggregate,
    }
    _persist(args.artifact.absolute(), payload)
    print(json.dumps({"artifact": str(args.artifact.absolute()), **aggregate}, indent=2))
    return 0 if aggregate["pass"] else 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument(
        "--runtime-python",
        type=Path,
        default=ROOT.parent / ".venv-vllm" / "bin" / "python",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=("adapter", "full"), help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.worker:
        if args.variant is None or args.repeat is None or args.run_dir is None:
            raise ValueError("worker mode requires variant, repeat, and run-dir")
        return _worker(
            config_path=args.config.absolute(),
            variant=args.variant,
            repeat=args.repeat,
            run_dir=args.run_dir.absolute(),
        )
    return _orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
