"""Child process for probing the exact vLLM environment and loading a model."""

from __future__ import annotations

import argparse
import json
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kvforge.models.registry import detect_quantization_method


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-load-smoke", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.10)
    return parser


def _reason(
    *,
    registered: bool,
    architecture_supported: bool,
    hardware_supported: bool,
    checkpoint_declares_format: bool,
) -> str:
    if not registered:
        return "quantization method is not registered by this vLLM version"
    if not architecture_supported:
        return "checkpoint architecture is not registered by this vLLM version"
    if not hardware_supported:
        return "GPU compute capability is below the vLLM quantization backend minimum"
    if checkpoint_declares_format:
        return "runtime, architecture, hardware, and checkpoint declaration are compatible"
    return "runtime can load this format, but this checkpoint does not declare that format"


def _build_runtime_report(model_path: Path) -> dict[str, Any]:
    import torch
    import vllm
    from vllm.model_executor.layers.quantization import (
        QUANTIZATION_METHODS,
        get_quantization_config,
    )
    from vllm.model_executor.models import ModelRegistry

    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    architectures = [str(item) for item in config.get("architectures", [])]
    supported_architectures = set(ModelRegistry.get_supported_archs())
    architecture_supported = bool(architectures) and all(
        item in supported_architectures for item in architectures
    )
    gpu_capabilities = [
        {
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "compute_capability": list(torch.cuda.get_device_capability(index)),
            "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
        }
        for index in range(torch.cuda.device_count())
    ]
    capability_numbers = [
        int(item["compute_capability"][0]) * 10 + int(item["compute_capability"][1])
        for item in gpu_capabilities
    ]
    checkpoint_method = detect_quantization_method(config)
    formats: dict[str, dict[str, Any]] = {}
    for name in ("fp8", "awq", "gptq"):
        registered = name in QUANTIZATION_METHODS
        minimum = None
        activation_dtypes: list[str] = []
        config_class = None
        config_filenames: list[str] = []
        if registered:
            cls = get_quantization_config(name)
            config_class = f"{cls.__module__}.{cls.__name__}"
            minimum = cls.get_min_capability()
            activation_dtypes = [str(item).removeprefix("torch.") for item in cls.get_supported_act_dtypes()]
            config_filenames = list(cls.get_config_filenames())
        hardware_supported = bool(capability_numbers) and (
            minimum is None or all(value >= minimum for value in capability_numbers)
        )
        checkpoint_declares = checkpoint_method == name
        formats[name] = {
            "runtime_registered": registered,
            "config_class": config_class,
            "minimum_compute_capability": minimum,
            "supported_activation_dtypes": activation_dtypes,
            "config_filenames": config_filenames,
            "hardware_supported": hardware_supported,
            "architecture_supported": architecture_supported,
            "runtime_format_supported": (
                registered and hardware_supported and architecture_supported
            ),
            "checkpoint_declares_format": checkpoint_declares,
            "checkpoint_loadable_as_this_format": (
                registered
                and hardware_supported
                and architecture_supported
                and checkpoint_declares
            ),
            "reason": _reason(
                registered=registered,
                architecture_supported=architecture_supported,
                hardware_supported=hardware_supported,
                checkpoint_declares_format=checkpoint_declares,
            ),
        }
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "model_path": str(model_path),
        "checkpoint": {
            "architectures": architectures,
            "declared_dtype": config.get("dtype", config.get("torch_dtype")),
            "quantization_method": checkpoint_method,
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "vllm": vllm.__version__,
            "registered_quantization_methods": list(QUANTIZATION_METHODS),
        },
        "hardware": {
            "cuda_available": torch.cuda.is_available(),
            "devices": gpu_capabilities,
        },
        "architecture": {
            "checkpoint_architectures": architectures,
            "supported_by_vllm": architecture_supported,
            "registry_size": len(supported_architectures),
        },
        "formats": formats,
        "vllm_load_status": "not_run",
        "load_smoke": {"requested": False, "status": "not_run"},
    }


def _run_load_smoke(
    report: dict[str, Any],
    *,
    model_path: Path,
    max_model_len: int,
    gpu_memory_utilization: float,
) -> None:
    from vllm import LLM, SamplingParams

    started = time.perf_counter()
    smoke: dict[str, Any] = {
        "requested": True,
        "status": "running",
        "scope": "load the checkpoint in its declared/native format and generate one token",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": True,
    }
    report["load_smoke"] = smoke
    try:
        engine = LLM(
            model=str(model_path),
            tokenizer=str(model_path),
            trust_remote_code=False,
            dtype="auto",
            tensor_parallel_size=1,
            max_model_len=max_model_len,
            max_num_seqs=1,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=True,
            seed=17,
        )
        outputs = engine.generate(
            ["Reply with exactly one short word."],
            SamplingParams(temperature=0.0, max_tokens=1, seed=17),
        )
        first = outputs[0]
        completion = first.outputs[0]
        smoke.update(
            {
                "status": "ok",
                "elapsed_seconds": time.perf_counter() - started,
                "prompt_token_count": len(first.prompt_token_ids),
                "completion_token_count": len(completion.token_ids),
                "generated_text": completion.text,
                "finish_reason": completion.finish_reason,
            }
        )
        report["vllm_load_status"] = "load_and_generate_ok"
    except Exception as exc:  # the full failure is part of the capability artifact
        smoke.update(
            {
                "status": "failed",
                "elapsed_seconds": time.perf_counter() - started,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        report["status"] = "load_smoke_failed"
        report["vllm_load_status"] = "failed"


def main() -> int:
    args = _parser().parse_args()
    model_path = args.model_path.expanduser().resolve()
    try:
        report = _build_runtime_report(model_path)
        if args.run_load_smoke:
            _run_load_smoke(
                report,
                model_path=model_path,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
            )
    except Exception as exc:
        report = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "probe_failed",
            "model_path": str(model_path),
            "vllm_load_status": "failed" if args.run_load_smoke else "not_run",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
