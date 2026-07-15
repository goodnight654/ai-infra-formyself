#!/usr/bin/env python3
"""Measure vLLM level-1/level-2 sleep memory and transition latency."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvforge.rl.rollout_manager import _json_request


def gpu_memory(index: int) -> dict[str, int]:
    command = [
        "nvidia-smi",
        f"--id={index}",
        "--query-gpu=memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    used, free, total = [int(value.strip()) for value in completed.stdout.strip().split(",")]
    return {"used_mib": used, "free_mib": free, "total_mib": total}


def call(base_url: str, path: str) -> float:
    return _json_request("POST", f"{base_url.rstrip('/')}{path}", {}, 300)[1]


def sleeping(base_url: str) -> bool:
    body, _ = _json_request("GET", f"{base_url.rstrip('/')}/is_sleeping", None, 30)
    return bool(body["is_sleeping"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8252")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    samples: list[dict[str, Any]] = []

    def sample(stage: str) -> None:
        time.sleep(0.1)
        samples.append({"stage": stage, "memory": gpu_memory(args.gpu), "is_sleeping": sleeping(args.url)})

    sample("ready_before")
    level1_sleep_s = call(args.url, "/sleep?level=1&mode=wait")
    sample("level1_sleeping")
    level1_wake_s = call(args.url, "/wake_up")
    sample("level1_ready")

    level2_sleep_s = call(args.url, "/sleep?level=2&mode=wait")
    sample("level2_sleeping")
    weights_wake_s = call(args.url, "/wake_up?tags=weights")
    sample("level2_weights_only")
    kv_wake_s = call(args.url, "/wake_up?tags=kv_cache")
    sample("level2_ready")

    by_stage = {item["stage"]: item for item in samples}
    ready = by_stage["ready_before"]["memory"]["used_mib"]
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "url": args.url,
        "physical_gpu": args.gpu,
        "samples": samples,
        "latency_s": {
            "level1_sleep": level1_sleep_s,
            "level1_wake": level1_wake_s,
            "level2_sleep": level2_sleep_s,
            "level2_wake_weights": weights_wake_s,
            "level2_wake_kv": kv_wake_s,
        },
        "released_mib": {
            "level1": ready - by_stage["level1_sleeping"]["memory"]["used_mib"],
            "level2": ready - by_stage["level2_sleeping"]["memory"]["used_mib"],
            "level2_weights_only": ready
            - by_stage["level2_weights_only"]["memory"]["used_mib"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
