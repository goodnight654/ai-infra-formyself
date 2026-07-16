"""Build and run vLLM engine processes from typed KVForge config."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from kvforge.runtime.config import RuntimeConfig
from kvforge.runtime.process_manager import ManagedProcess


@dataclass(frozen=True)
class EngineSpec:
    name: str
    command: tuple[str, ...]
    environment: dict[str, str]
    port: int
    log_path: Path

    def managed_process(self) -> ManagedProcess:
        return ManagedProcess(self.name, self.command, self.environment, self.log_path)


def build_engine_spec(
    config: RuntimeConfig,
    *,
    port: int | None = None,
    cuda_devices: tuple[int, ...] | None = None,
    name: str | None = None,
) -> EngineSpec:
    model = config.model
    serve = config.serve
    selected_port = port if port is not None else serve.port
    selected_devices = cuda_devices if cuda_devices is not None else serve.cuda_devices
    tp_size = serve.tensor_parallel_size if serve.parallel_mode == "tp" else 1
    command = [
        str(serve.vllm_bin),
        "serve",
        str(model.path),
        "--host",
        serve.host,
        "--port",
        str(selected_port),
        "--served-model-name",
        model.served_name,
        "--tensor-parallel-size",
        str(tp_size),
        "--pipeline-parallel-size",
        "1",
        "--dtype",
        model.dtype,
        "--max-model-len",
        str(model.max_model_len),
        "--gpu-memory-utilization",
        str(serve.gpu_memory_utilization),
        "--max-num-seqs",
        str(serve.max_num_seqs),
        "--max-num-batched-tokens",
        str(serve.max_num_batched_tokens),
        "--kv-cache-dtype",
        serve.kv_cache_dtype,
        "--no-enable-log-requests",
    ]
    if serve.block_size is not None:
        command.extend(["--block-size", str(serve.block_size)])
    if serve.enable_prompt_tokens_details:
        command.append("--enable-prompt-tokens-details")
    if serve.enable_kv_cache_metrics:
        command.extend(
            ["--kv-cache-metrics", "--kv-cache-metrics-sample", str(serve.kv_cache_metrics_sample)]
        )
    if serve.enable_mfu_metrics:
        command.append("--enable-mfu-metrics")
    command.append("--enable-prefix-caching" if serve.enable_prefix_caching else "--no-enable-prefix-caching")
    command.append("--enable-chunked-prefill" if serve.enable_chunked_prefill else "--no-enable-chunked-prefill")
    if serve.calculate_kv_scales:
        command.append("--calculate-kv-scales")
    if serve.optimization_level is not None:
        command.extend(["--optimization-level", str(serve.optimization_level)])
    if serve.spec_method:
        command.extend(["--spec-method", serve.spec_method])
    if serve.spec_model:
        command.extend(["--spec-model", str(serve.spec_model)])
    if serve.spec_tokens is not None:
        command.extend(["--spec-tokens", str(serve.spec_tokens)])
    if serve.enforce_eager:
        command.append("--enforce-eager")
    if serve.enable_sleep_mode:
        command.append("--enable-sleep-mode")
    if serve.enable_lora:
        command.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(serve.max_lora_rank),
                "--max-loras",
                str(serve.max_loras),
                "--max-cpu-loras",
                str(serve.max_cpu_loras),
                "--lora-dtype",
                serve.lora_dtype,
            ]
        )
    if serve.weight_transfer_backend:
        command.extend(
            [
                "--weight-transfer-config",
                json.dumps({"backend": serve.weight_transfer_backend}),
            ]
        )
    if serve.kv_transfer_config:
        command.extend(["--kv-transfer-config", json.dumps(serve.kv_transfer_config)])
    if serve.worker_extension_cls:
        command.extend(["--worker-extension-cls", serve.worker_extension_cls])
    if tp_size > 1 and serve.disable_custom_all_reduce:
        command.append("--disable-custom-all-reduce")
    if model.trust_remote_code:
        command.append("--trust-remote-code")
    if model.tokenizer_path and model.tokenizer_path != model.path:
        command.extend(["--tokenizer", str(model.tokenizer_path)])

    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(device) for device in selected_devices)
    environment["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    environment["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if serve.use_v2_model_runner is not None:
        environment["VLLM_USE_V2_MODEL_RUNNER"] = (
            "1" if serve.use_v2_model_runner else "0"
        )
    else:
        environment.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    if serve.enable_dev_endpoints:
        # vLLM deliberately gates reset/sleep/weight-update APIs behind this
        # local-development switch because they must not be publicly exposed.
        environment["VLLM_SERVER_DEV_MODE"] = "1"
    else:
        environment.pop("VLLM_SERVER_DEV_MODE", None)
    if serve.allow_insecure_serialization:
        environment["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    else:
        environment.pop("VLLM_ALLOW_INSECURE_SERIALIZATION", None)
    if serve.allow_runtime_lora_updating:
        # vLLM deliberately restricts this endpoint to trusted local
        # development. KVForge keeps it opt-in and validates enable_lora.
        environment["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    else:
        environment.pop("VLLM_ALLOW_RUNTIME_LORA_UPDATING", None)
    if serve.lmcache_config_file is not None:
        environment["LMCACHE_CONFIG_FILE"] = str(serve.lmcache_config_file)
        # LMCache hashes cache keys in the engine process.  A fixed hash seed is
        # required so cache identities remain stable across engine processes and
        # is also enforced by LMCache's own startup validation.
        environment["PYTHONHASHSEED"] = "0"
    else:
        environment.pop("LMCACHE_CONFIG_FILE", None)
    if (
        serve.nccl_p2p_disable
        and (tp_size > 1 or serve.weight_transfer_backend in {"nccl", "sparse_nccl"})
    ):
        environment["NCCL_P2P_DISABLE"] = "1"
    else:
        environment.pop("NCCL_P2P_DISABLE", None)
    vllm_bin_dir = str(serve.vllm_bin.parent)
    environment["PATH"] = f"{vllm_bin_dir}:{environment.get('PATH', '')}"
    package_root = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = (
        f"{package_root}:{environment['PYTHONPATH']}"
        if environment.get("PYTHONPATH")
        else package_root
    )
    engine_name = name or f"{config.name}-{serve.parallel_mode}"
    return EngineSpec(
        name=engine_name,
        command=tuple(command),
        environment=environment,
        port=selected_port,
        log_path=serve.log_dir / f"{engine_name}.log",
    )
