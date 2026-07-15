"""KVForge command-line interface.

The first milestone deliberately uses only the standard library at the CLI
layer. GPU-heavy dependencies are imported only by the command that needs them,
so hardware inventory and model-config inspection remain usable in a partially
prepared environment.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Sequence

from kvforge.hardware.topology import collect_hardware_profile
from kvforge.models.registry import attach_capability_probe, inspect_model


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvforge",
        description="Dual-GPU LLM post-training and serving runtime",
    )
    top = parser.add_subparsers(dest="domain", required=True)

    hardware = top.add_parser("hardware", help="Profile hardware and software")
    hardware_commands = hardware.add_subparsers(dest="hardware_command", required=True)
    profile = hardware_commands.add_parser("profile", help="Write M0 hardware manifests")
    profile.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    profile.add_argument(
        "--extra-python",
        type=Path,
        action="append",
        default=[],
        help="Additional Python interpreter to probe; may be repeated",
    )
    profile.add_argument("--timeout-sec", type=float, default=15.0)

    model = top.add_parser("model", help="Inspect a local model checkpoint")
    model_commands = model.add_subparsers(dest="model_command", required=True)
    inspect = model_commands.add_parser("inspect", help="Build a model/KV manifest")
    inspect.add_argument("--model-path", type=Path, required=True)
    inspect.add_argument("--output", type=Path, default=Path("artifacts/model_manifest.json"))
    inspect.add_argument(
        "--kv-dtype",
        choices=("fp32", "float32", "fp16", "float16", "bf16", "bfloat16", "fp8"),
        default="bf16",
    )
    inspect.add_argument(
        "--available-kv-memory-gib",
        type=float,
        help="If supplied, estimate the total KV token capacity",
    )
    inspect.add_argument(
        "--capability-probe",
        type=Path,
        help="Attach a previously generated model probe artifact to the manifest",
    )
    probe = model_commands.add_parser(
        "probe",
        help="Probe FP8/AWQ/GPTQ support and optionally load the checkpoint with vLLM",
    )
    probe.add_argument("--model-path", type=Path, required=True)
    probe.add_argument("--runtime-python", type=Path, required=True)
    probe.add_argument("--output", type=Path, required=True)
    probe.add_argument("--run-load-smoke", action="store_true")
    probe.add_argument("--timeout-sec", type=float, default=300.0)
    probe.add_argument("--max-model-len", type=int, default=128)
    probe.add_argument("--gpu-memory-utilization", type=float, default=0.10)

    placement = top.add_parser("placement", help="Recommend a hardware-aware placement")
    placement_commands = placement.add_subparsers(dest="placement_command", required=True)
    recommend = placement_commands.add_parser("recommend", help="Choose Single, TP, or DP")
    recommend.add_argument("--hardware-manifest", type=Path, required=True)
    recommend.add_argument("--model-manifest", type=Path, required=True)
    recommend.add_argument("--input-tokens", type=int, required=True)
    recommend.add_argument("--output-tokens", type=int, required=True)
    recommend.add_argument("--concurrency", type=int, required=True)
    recommend.add_argument(
        "--objective",
        choices=("throughput", "latency", "capacity"),
        default="throughput",
    )
    recommend.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    recommend.add_argument("--output", type=Path, required=True)

    serve = top.add_parser("serve", help="Run a config-driven vLLM service")
    serve.add_argument("--config", type=Path, required=True)

    infer = top.add_parser("infer", help="Run config-driven offline inference")
    infer.add_argument("--config", type=Path, required=True)
    infer.add_argument("--prompt", action="append", default=[])
    infer.add_argument("--max-tokens", type=int, default=64)
    infer.add_argument("--output", type=Path, required=True)

    bench = top.add_parser("bench", help="Benchmark a running KVForge service")
    bench.add_argument("--config", type=Path, required=True)
    bench.add_argument("--output-dir", type=Path, required=True)
    bench.add_argument("--input-len", type=int)
    bench.add_argument("--output-len", type=int)
    bench.add_argument("--concurrency", type=int)
    bench.add_argument("--requests", type=int)

    train = top.add_parser("train", help="Run config-driven post-training")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--algorithm", choices=("sft",), default="sft")
    train.add_argument("--resume-from", type=Path)
    train.add_argument("--max-steps", type=int)

    rl = top.add_parser("rl", help="Run config-driven online RL")
    rl.add_argument("--config", type=Path, required=True)
    rl.add_argument("--algorithm", choices=("grpo",), default="grpo")
    rl.add_argument("--resume-from", type=Path)
    rl.add_argument("--max-steps", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.domain == "hardware" and args.hardware_command == "profile":
        result = collect_hardware_profile(
            output_dir=args.output_dir,
            extra_python=args.extra_python,
            timeout_sec=args.timeout_sec,
        )
        print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
        return 0

    if args.domain == "model" and args.model_command == "inspect":
        result = inspect_model(
            args.model_path,
            kv_dtype=args.kv_dtype,
            available_kv_memory_gib=args.available_kv_memory_gib,
        )
        if args.capability_probe:
            probe = json.loads(args.capability_probe.read_text(encoding="utf-8"))
            result = attach_capability_probe(
                result,
                probe,
                probe_artifact=args.capability_probe,
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.domain == "model" and args.model_command == "probe":
        from kvforge.models.capability import probe_model_capabilities

        result = probe_model_capabilities(
            args.model_path,
            runtime_python=args.runtime_python,
            run_load_smoke=args.run_load_smoke,
            timeout_sec=args.timeout_sec,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("status") == "ok" else 2

    if args.domain == "placement" and args.placement_command == "recommend":
        from kvforge.runtime.placement import AutoPlacementProfile, recommend_placement

        profile = AutoPlacementProfile.from_artifacts(
            args.hardware_manifest,
            args.model_manifest,
            input_tokens=args.input_tokens,
            output_tokens=args.output_tokens,
            concurrency=args.concurrency,
            objective=args.objective,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        result = recommend_placement(profile).to_dict()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.domain == "serve":
        from kvforge.runtime.config import load_runtime_config
        from kvforge.runtime.placement import resolve_auto_placement
        from kvforge.serve.api_server import run_server

        config, _ = resolve_auto_placement(load_runtime_config(args.config))
        return run_server(config)

    if args.domain == "infer":
        from kvforge.runtime.config import load_runtime_config
        from kvforge.runtime.placement import resolve_auto_placement
        from kvforge.serve.offline import run_offline_inference

        config, _ = resolve_auto_placement(load_runtime_config(args.config))
        prompts = args.prompt or ["Explain why KV cache improves autoregressive decoding."]
        result = run_offline_inference(
            config,
            prompts,
            args.output,
            max_tokens=args.max_tokens,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.domain == "bench":
        from kvforge.benchmark.runner import run_benchmark, with_benchmark_overrides
        from kvforge.runtime.config import load_runtime_config
        from kvforge.runtime.placement import resolve_auto_placement

        config, _ = resolve_auto_placement(load_runtime_config(args.config))
        benchmark = with_benchmark_overrides(
            config.benchmark,
            input_len=args.input_len,
            output_len=args.output_len,
            concurrency=args.concurrency,
            requests=args.requests,
        )
        result = asyncio.run(
            run_benchmark(config, args.output_dir, benchmark_override=benchmark)
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 2 if result["failed_requests"] else 0

    if args.domain == "train":
        from kvforge.train.config import load_train_config
        from kvforge.train.sft import run_sft

        config = load_train_config(args.config)
        if config.algorithm != args.algorithm:
            raise ValueError(
                f"CLI algorithm {args.algorithm} does not match config {config.algorithm}"
            )
        result = run_sft(
            config,
            resume_from=args.resume_from,
            max_steps_override=args.max_steps,
        )
        if result.get("rank", 0) == 0:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.domain == "rl":
        from kvforge.rl.config import load_rl_config
        from kvforge.rl.trainer import run_grpo

        config = load_rl_config(args.config)
        if config.algorithm != args.algorithm:
            raise ValueError(
                f"CLI algorithm {args.algorithm} does not match config {config.algorithm}"
            )
        result = run_grpo(
            config,
            resume_from=args.resume_from,
            max_steps_override=args.max_steps,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    raise AssertionError("unreachable command")


if __name__ == "__main__":
    raise SystemExit(main())
