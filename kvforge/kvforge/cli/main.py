"""KVForge command-line interface.

The first milestone deliberately uses only the standard library at the CLI
layer. GPU-heavy dependencies are imported only by the command that needs them,
so hardware inventory and model-config inspection remain usable in a partially
prepared environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from kvforge.hardware.topology import collect_hardware_profile
from kvforge.models.registry import inspect_model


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
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    raise AssertionError("unreachable command")


if __name__ == "__main__":
    raise SystemExit(main())

