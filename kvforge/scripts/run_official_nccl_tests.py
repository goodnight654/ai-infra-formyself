#!/usr/bin/env python3
"""Run pinned NVIDIA nccl-tests with a minimal, non-secret environment."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-bytes", default="1M")
    parser.add_argument("--max-bytes", default="64M")
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--timeout-sec", type=int, default=60)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    source = root / "third_party" / "nccl-tests"
    build = source / "build"
    prefix = root / "third_party" / "nccl-prefix"
    source_commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    environment = {
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "LANG": "C.UTF-8",
        "LD_LIBRARY_PATH": f"{prefix / 'lib'}:/usr/local/cuda/lib64",
        "CUDA_VISIBLE_DEVICES": "0,1",
        "NCCL_P2P_DISABLE": "1",
        "NCCL_DEBUG": "WARN",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, object]] = []
    for binary_name, result_name in (
        ("all_reduce_perf", "nccl_tests_all_reduce.json"),
        ("all_gather_perf", "nccl_tests_all_gather.json"),
        ("broadcast_perf", "nccl_tests_broadcast.json"),
    ):
        result_path = args.output_dir.resolve() / result_name
        # nccl-tests intentionally avoids clobbering an existing JSON file.
        # Remove only this known generated output so every run is fresh.
        result_path.unlink(missing_ok=True)
        command = [
            str(build / binary_name),
            "-b",
            args.min_bytes,
            "-e",
            args.max_bytes,
            "-f",
            str(args.factor),
            "-g",
            "2",
            "-w",
            str(args.warmup),
            "-n",
            str(args.repeat),
            "-c",
            "1",
            "-T",
            str(args.timeout_sec),
            "-J",
            str(result_path),
        ]
        completed = subprocess.run(
            command,
            cwd=root,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=args.timeout_sec + 30,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"{binary_name} failed with {completed.returncode}\n"
                f"stdout:\n{completed.stdout[-4000:]}\n"
                f"stderr:\n{completed.stderr[-4000:]}"
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        payload["kvforge_metadata"] = {
            "source_url": "https://github.com/NVIDIA/nccl-tests",
            "source_commit": source_commit,
            "run_at_utc": datetime.now(timezone.utc).isoformat(),
            "environment_policy": "minimal allowlist; secrets and desktop state excluded",
        }
        result_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        outputs.append(
            {
                "binary": binary_name,
                "path": str(result_path),
                "average_bus_bandwidth": payload.get("average_bus_bandwidth"),
                "out_of_bounds": payload.get("out_of_bounds"),
                "errors": payload.get("errors"),
            }
        )
        print(f"{binary_name}: wrote {result_path}")

    build_manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": "https://github.com/NVIDIA/nccl-tests",
        "source_commit": source_commit,
        "cuda_home": "/usr/local/cuda",
        "nccl_package_root": str(
            (root / "../.venv-vllm/lib/python3.13/site-packages/nvidia/nccl").resolve()
        ),
        "run_environment": {
            key: environment[key]
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "NCCL_P2P_DISABLE",
                "NCCL_DEBUG",
            )
        },
        "results": outputs,
    }
    manifest_path = args.output_dir / "nccl_tests_manifest.json"
    manifest_path.write_text(
        json.dumps(build_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
