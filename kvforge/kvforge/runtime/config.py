"""Typed KVForge configuration loaded from YAML."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _expand_path(value: str | Path, base_dir: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    combined = base_dir / expanded if not expanded.is_absolute() else expanded
    # abspath normalizes '..' without resolving virtualenv/model symlinks.
    return Path(os.path.abspath(combined))


@dataclass(frozen=True)
class ModelConfig:
    path: Path
    served_name: str
    tokenizer_path: Path | None = None
    trust_remote_code: bool = False
    dtype: str = "bfloat16"
    max_model_len: int = 4096


@dataclass(frozen=True)
class ServeConfig:
    parallel_mode: str = "single"
    host: str = "127.0.0.1"
    port: int = 8000
    tensor_parallel_size: int = 1
    data_parallel_size: int = 1
    replica_ports: tuple[int, ...] = ()
    cuda_devices: tuple[int, ...] = (0,)
    gpu_memory_utilization: float = 0.25
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    enforce_eager: bool = True
    optimization_level: int | None = None
    spec_method: str | None = None
    spec_model: Path | None = None
    spec_tokens: int | None = None
    use_v2_model_runner: bool | None = None
    disable_custom_all_reduce: bool = True
    nccl_p2p_disable: bool = True
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 8192
    kv_cache_dtype: str = "auto"
    calculate_kv_scales: bool = False
    vllm_bin: Path = Path("vllm")
    log_dir: Path = Path("benchmarks/raw/server_logs")
    router_policy: str = "round_robin"
    stable_prefix_tokens: int = 128
    prefix_affinity_weight: float = 1.0
    queue_weight: float = 0.20
    kv_watermark_weight: float = 0.40
    request_cost_weight: float = 0.10
    policy_state_path: Path = Path("artifacts/policy_state.json")
    route_log_path: Path = Path("benchmarks/raw/routing_decisions.jsonl")
    backend_metrics_interval_sec: float = 0.25
    enable_prompt_tokens_details: bool = True
    enable_kv_cache_metrics: bool = True
    kv_cache_metrics_sample: float = 1.0
    enable_mfu_metrics: bool = False
    enable_dev_endpoints: bool = False
    enable_sleep_mode: bool = False
    enable_lora: bool = False
    max_lora_rank: int = 16
    max_loras: int = 1
    max_cpu_loras: int = 1
    lora_dtype: str = "auto"
    allow_runtime_lora_updating: bool = False
    weight_transfer_backend: str | None = None
    kv_transfer_config: dict[str, Any] | None = None
    lmcache_config_file: Path | None = None
    worker_extension_cls: str = ""
    allow_insecure_serialization: bool = False
    block_size: int | None = None
    auto_hardware_manifest: Path | None = None
    auto_model_manifest: Path | None = None
    auto_objective: str = "throughput"
    auto_input_tokens: int = 128
    auto_output_tokens: int = 128
    auto_concurrency: int = 1


@dataclass(frozen=True)
class BenchmarkConfig:
    input_len: int = 128
    output_len: int = 64
    concurrency: int = 4
    requests: int = 16
    warmup_requests: int = 4
    prompt_token_id: int = 100
    unique_prompts: bool = True
    prompt_pattern: str = "exact"
    shared_prefix_len: int = 0
    prefix_groups: int = 1
    request_timeout_sec: float = 300.0
    monitor_interval_sec: float = 0.1
    seed: int = 20260716
    temperature: float = 0.0
    top_p: float = 1.0
    slo_ttft_ms: float = 100.0
    slo_itl_ms: float = 10.0
    slo_e2e_ms: float = 5000.0


@dataclass(frozen=True)
class RuntimeConfig:
    name: str
    model: ModelConfig
    serve: ServeConfig
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    source_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)

        def convert(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, tuple):
                return [convert(item) for item in value]
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            return value

        return convert(payload)


def load_runtime_config(path: Path) -> RuntimeConfig:
    path = Path(path).expanduser().absolute()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("runtime config must be a YAML mapping")
    base = path.parent
    model_data = dict(data.get("model") or {})
    serve_data = dict(data.get("serve") or {})
    benchmark_data = dict(data.get("benchmark") or {})

    model_path = _expand_path(model_data.pop("path"), base)
    tokenizer_raw = model_data.pop("tokenizer_path", None)
    model = ModelConfig(
        path=model_path,
        tokenizer_path=_expand_path(tokenizer_raw, base) if tokenizer_raw else None,
        **model_data,
    )
    vllm_bin = _expand_path(serve_data.pop("vllm_bin", "vllm"), base)
    log_dir = _expand_path(
        serve_data.pop("log_dir", "../../benchmarks/raw/server_logs"),
        base,
    )
    policy_state_path = _expand_path(
        serve_data.pop("policy_state_path", "../../artifacts/policy_state.json"),
        base,
    )
    route_log_path = _expand_path(
        serve_data.pop(
            "route_log_path",
            "../../benchmarks/raw/routing_decisions.jsonl",
        ),
        base,
    )
    auto_hardware_raw = serve_data.pop("auto_hardware_manifest", None)
    auto_model_raw = serve_data.pop("auto_model_manifest", None)
    spec_model_raw = serve_data.pop("spec_model", None)
    lmcache_config_raw = serve_data.pop("lmcache_config_file", None)
    serve = ServeConfig(
        vllm_bin=vllm_bin,
        log_dir=log_dir,
        policy_state_path=policy_state_path,
        route_log_path=route_log_path,
        auto_hardware_manifest=(
            _expand_path(auto_hardware_raw, base) if auto_hardware_raw else None
        ),
        auto_model_manifest=(
            _expand_path(auto_model_raw, base) if auto_model_raw else None
        ),
        spec_model=_expand_path(spec_model_raw, base) if spec_model_raw else None,
        lmcache_config_file=(
            _expand_path(lmcache_config_raw, base) if lmcache_config_raw else None
        ),
        replica_ports=tuple(int(value) for value in serve_data.pop("replica_ports", ())),
        cuda_devices=tuple(int(value) for value in serve_data.pop("cuda_devices", (0,))),
        **serve_data,
    )
    benchmark = BenchmarkConfig(**benchmark_data)
    config = RuntimeConfig(
        name=str(data.get("name") or path.stem),
        model=model,
        serve=serve,
        benchmark=benchmark,
        source_path=path,
    )
    validate_runtime_config(config)
    return config


def validate_runtime_config(config: RuntimeConfig) -> None:
    mode = config.serve.parallel_mode
    if mode not in {"auto", "single", "tp", "dp"}:
        raise ValueError(f"parallel_mode must be auto, single, tp, or dp; got {mode}")
    if not config.model.path.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {config.model.path}")
    if not 0 < config.serve.gpu_memory_utilization < 1:
        raise ValueError("gpu_memory_utilization must be between 0 and 1")
    if config.model.max_model_len <= 0:
        raise ValueError("max_model_len must be positive")
    if (
        config.serve.optimization_level is not None
        and config.serve.optimization_level not in {0, 1, 2, 3}
    ):
        raise ValueError("optimization_level must be 0, 1, 2, 3, or omitted")
    if config.serve.spec_tokens is not None and config.serve.spec_tokens <= 0:
        raise ValueError("spec_tokens must be positive")
    if config.serve.spec_model is not None and not config.serve.spec_model.is_dir():
        raise FileNotFoundError(
            f"draft model directory does not exist: {config.serve.spec_model}"
        )
    if config.serve.spec_tokens is not None and not (
        config.serve.spec_model or config.serve.spec_method
    ):
        raise ValueError("spec_tokens requires spec_model or spec_method")
    if (
        config.serve.spec_model or config.serve.spec_method
    ) and config.serve.spec_tokens is None:
        raise ValueError("speculative decoding requires spec_tokens")
    if config.serve.block_size is not None and config.serve.block_size not in {8, 16, 32, 64, 128}:
        raise ValueError("block_size must be one of 8, 16, 32, 64, or 128")
    if config.serve.auto_objective not in {"throughput", "latency", "capacity"}:
        raise ValueError("auto_objective must be throughput, latency, or capacity")
    if any(
        value <= 0
        for value in (
            config.serve.auto_input_tokens,
            config.serve.auto_output_tokens,
            config.serve.auto_concurrency,
        )
    ):
        raise ValueError("auto placement token lengths and concurrency must be positive")
    if mode == "auto":
        manifests = (
            config.serve.auto_hardware_manifest,
            config.serve.auto_model_manifest,
        )
        if any(path is None or not path.is_file() for path in manifests):
            raise ValueError("auto mode requires existing hardware and model manifests")
        if not config.serve.cuda_devices:
            raise ValueError("auto mode requires at least one CUDA device")
    elif mode == "single":
        if config.serve.tensor_parallel_size != 1 or config.serve.data_parallel_size != 1:
            raise ValueError("single mode requires TP=1 and DP=1")
        if len(config.serve.cuda_devices) != 1:
            raise ValueError("single mode requires exactly one CUDA device")
    elif mode == "tp":
        if config.serve.data_parallel_size != 1:
            raise ValueError("tp mode requires data_parallel_size=1")
        if len(config.serve.cuda_devices) < config.serve.tensor_parallel_size:
            raise ValueError("tp mode has fewer CUDA devices than TP ranks")
    else:
        if config.serve.tensor_parallel_size != 1:
            raise ValueError("independent-replica dp mode currently requires TP=1")
        if config.serve.data_parallel_size < 2:
            raise ValueError("dp mode requires at least two replicas")
        if len(config.serve.cuda_devices) != config.serve.data_parallel_size:
            raise ValueError("dp mode requires one CUDA device per replica")
        if len(config.serve.replica_ports) != config.serve.data_parallel_size:
            raise ValueError("dp mode requires one replica port per replica")
        if config.serve.port in config.serve.replica_ports:
            raise ValueError("public DP port must differ from replica ports")
        if config.serve.router_policy not in {
            "round_robin",
            "least_queue",
            "prefix_affinity",
        }:
            raise ValueError("unsupported DP router_policy")
    if config.serve.stable_prefix_tokens <= 0:
        raise ValueError("stable_prefix_tokens must be positive")
    if config.benchmark.temperature < 0:
        raise ValueError("benchmark temperature must be non-negative")
    if not 0 < config.benchmark.top_p <= 1:
        raise ValueError("benchmark top_p must be in (0, 1]")
    if config.serve.backend_metrics_interval_sec <= 0:
        raise ValueError("backend_metrics_interval_sec must be positive")
    if not 0 < config.serve.kv_cache_metrics_sample <= 1:
        raise ValueError("kv_cache_metrics_sample must be in (0, 1]")
    if config.serve.weight_transfer_backend not in {None, "nccl", "ipc", "sparse_nccl"}:
        raise ValueError("unsupported weight_transfer_backend")
    if config.serve.max_lora_rank <= 0:
        raise ValueError("max_lora_rank must be positive")
    if config.serve.max_loras <= 0 or config.serve.max_cpu_loras <= 0:
        raise ValueError("max_loras and max_cpu_loras must be positive")
    if config.serve.max_cpu_loras < config.serve.max_loras:
        raise ValueError("max_cpu_loras must be greater than or equal to max_loras")
    if config.serve.lora_dtype not in {"auto", "float16", "bfloat16", "float32"}:
        raise ValueError("unsupported lora_dtype")
    if config.serve.allow_runtime_lora_updating and not config.serve.enable_lora:
        raise ValueError("runtime LoRA updating requires enable_lora")
    if config.serve.kv_transfer_config is not None:
        transfer = config.serve.kv_transfer_config
        if not isinstance(transfer, dict):
            raise ValueError("kv_transfer_config must be a mapping")
        if not transfer.get("kv_connector") or not transfer.get("kv_role"):
            raise ValueError("kv_transfer_config requires kv_connector and kv_role")
        if transfer["kv_role"] not in {"kv_both", "kv_producer", "kv_consumer"}:
            raise ValueError("unsupported kv_transfer_config kv_role")
    if config.serve.lmcache_config_file is not None:
        if not config.serve.lmcache_config_file.is_file():
            raise FileNotFoundError(config.serve.lmcache_config_file)
        connector = (config.serve.kv_transfer_config or {}).get("kv_connector", "")
        if "LMCache" not in connector:
            raise ValueError("lmcache_config_file requires an LMCache KV connector")
    if config.serve.allow_insecure_serialization and config.serve.weight_transfer_backend != "ipc":
        raise ValueError("insecure serialization is only required by HTTP IPC transfer")
    for value in (
        config.benchmark.input_len,
        config.benchmark.output_len,
        config.benchmark.concurrency,
        config.benchmark.requests,
    ):
        if value <= 0:
            raise ValueError("benchmark lengths, concurrency, and requests must be positive")
    if config.benchmark.warmup_requests < 0:
        raise ValueError("warmup_requests must be non-negative")
    if config.benchmark.prompt_pattern not in {"exact", "shared_prefix"}:
        raise ValueError("prompt_pattern must be exact or shared_prefix")
    if config.benchmark.prefix_groups <= 0:
        raise ValueError("prefix_groups must be positive")
    if config.benchmark.prompt_pattern == "shared_prefix":
        if not 0 < config.benchmark.shared_prefix_len < config.benchmark.input_len:
            raise ValueError("shared_prefix_len must be between 0 and input_len")
