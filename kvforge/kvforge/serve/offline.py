"""Config-driven vLLM offline inference."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from kvforge.runtime.config import RuntimeConfig


def run_offline_inference(
    config: RuntimeConfig,
    prompts: list[str],
    output: Path,
    max_tokens: int = 64,
) -> dict[str, object]:
    serve = config.serve
    if serve.parallel_mode == "dp":
        raise ValueError(
            "offline infer currently supports single or tp; use bench for DP replicas"
        )
    os.environ.pop("LD_LIBRARY_PATH", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(value) for value in serve.cuda_devices)
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if serve.use_v2_model_runner is not None:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = (
            "1" if serve.use_v2_model_runner else "0"
        )
    else:
        os.environ.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    if serve.parallel_mode == "tp" and serve.nccl_p2p_disable:
        os.environ["NCCL_P2P_DISABLE"] = "1"

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    started = time.perf_counter()
    optimization_kwargs = (
        {"optimization_level": serve.optimization_level}
        if serve.optimization_level is not None
        else {}
    )
    speculative_kwargs = {
        key: value
        for key, value in {
            "spec_method": serve.spec_method,
            "spec_model": str(serve.spec_model) if serve.spec_model else None,
            "spec_tokens": serve.spec_tokens,
        }.items()
        if value is not None
    }
    engine = LLM(
        model=str(config.model.path),
        tensor_parallel_size=serve.tensor_parallel_size,
        dtype=config.model.dtype,
        max_model_len=config.model.max_model_len,
        gpu_memory_utilization=serve.gpu_memory_utilization,
        enable_prefix_caching=serve.enable_prefix_caching,
        enable_chunked_prefill=serve.enable_chunked_prefill,
        enforce_eager=serve.enforce_eager,
        disable_custom_all_reduce=(
            serve.parallel_mode == "tp" and serve.disable_custom_all_reduce
        ),
        trust_remote_code=config.model.trust_remote_code,
        **optimization_kwargs,
        **speculative_kwargs,
    )
    load_seconds = time.perf_counter() - started
    generation_started = time.perf_counter()
    results = engine.generate(
        prompts,
        SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=42),
    )
    generation_seconds = time.perf_counter() - generation_started
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "prompts": prompts,
        "outputs": [result.outputs[0].text for result in results],
        "status": "ok",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload
