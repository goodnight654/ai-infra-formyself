#!/usr/bin/env python3
"""Load a local model in vLLM, generate a deterministic sample, and save evidence."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/vllm_model_smoke.json"))
    parser.add_argument("--tensor-parallel-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.25)
    parser.add_argument(
        "--enable-custom-all-reduce",
        action="store_true",
        help="Use vLLM custom all-reduce for TP; disabled by default on this PHB host",
    )
    parser.add_argument("--prompt", default="Explain in one sentence why KV cache helps decoding.")
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    started = time.perf_counter()
    disable_custom_all_reduce = (
        args.tensor_parallel_size > 1 and not args.enable_custom_all_reduce
    )
    engine = LLM(
        model=str(args.model_path.expanduser().resolve()),
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        trust_remote_code=False,
        disable_custom_all_reduce=disable_custom_all_reduce,
    )
    load_seconds = time.perf_counter() - started
    generation_started = time.perf_counter()
    outputs = engine.generate(
        [args.prompt],
        SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=42),
    )
    generation_seconds = time.perf_counter() - generation_started
    text = outputs[0].outputs[0].text

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "vllm": vllm.__version__,
        "model_path": str(args.model_path.expanduser().resolve()),
        "tensor_parallel_size": args.tensor_parallel_size,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "disable_custom_all_reduce": disable_custom_all_reduce,
        "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
        "load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "generated_text": text,
        "status": "ok",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
