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
    disable_custom_all_reduce: bool = True
    nccl_p2p_disable: bool = True
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 8192
    kv_cache_dtype: str = "auto"
    vllm_bin: Path = Path("vllm")
    log_dir: Path = Path("benchmarks/raw/server_logs")


@dataclass(frozen=True)
class BenchmarkConfig:
    input_len: int = 128
    output_len: int = 64
    concurrency: int = 4
    requests: int = 16
    warmup_requests: int = 4
    prompt_token_id: int = 100
    unique_prompts: bool = True
    request_timeout_sec: float = 300.0
    monitor_interval_sec: float = 0.1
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
    serve = ServeConfig(
        vllm_bin=vllm_bin,
        log_dir=log_dir,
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
    if mode not in {"single", "tp", "dp"}:
        raise ValueError(f"parallel_mode must be single, tp, or dp; got {mode}")
    if not config.model.path.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {config.model.path}")
    if not 0 < config.serve.gpu_memory_utilization < 1:
        raise ValueError("gpu_memory_utilization must be between 0 and 1")
    if config.model.max_model_len <= 0:
        raise ValueError("max_model_len must be positive")
    if mode == "single":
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
    for value in (
        config.benchmark.input_len,
        config.benchmark.output_len,
        config.benchmark.concurrency,
        config.benchmark.requests,
    ):
        if value <= 0:
            raise ValueError("benchmark lengths, concurrency, and requests must be positive")
