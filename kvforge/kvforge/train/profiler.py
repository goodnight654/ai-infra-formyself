"""Bounded torch.profiler capture and compact operator summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


class TrainingProfiler:
    def __init__(self, *, enabled: bool, active_steps: int, trace_dir: Path, rank: int) -> None:
        self.enabled = enabled
        self.active_steps = active_steps
        self.trace_dir = Path(trace_dir)
        self.rank = rank
        self.profiler: Any | None = None

    def start(self) -> None:
        if not self.enabled:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=0,
                warmup=0,
                active=self.active_steps,
                repeat=1,
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )
        self.profiler.start()

    def step(self) -> None:
        if self.profiler is not None:
            self.profiler.step()

    def stop(self) -> dict[str, Any]:
        if self.profiler is None:
            return {"enabled": False}
        self.profiler.stop()
        trace_path = self.trace_dir / f"rank-{self.rank}.json.gz"
        self.profiler.export_chrome_trace(str(trace_path))
        events = list(self.profiler.key_averages())

        def device_time(event: Any) -> float:
            return float(
                getattr(
                    event,
                    "self_device_time_total",
                    getattr(event, "self_cuda_time_total", 0.0),
                )
            )

        top = sorted(events, key=device_time, reverse=True)[:30]
        communication_us = sum(
            device_time(event)
            for event in events
            if str(event.key).startswith("ncclDevKernel_")
        )
        summary = {
            "enabled": True,
            "trace_path": str(trace_path),
            "event_count": len(events),
            "communication_self_device_time_us": communication_us,
            "communication_definition": (
                "sum of low-level ncclDevKernel_* self device time; parent c10d/FSDP "
                "events are excluded to avoid double counting"
            ),
            "top_operators": [
                {
                    "key": str(event.key),
                    "count": int(event.count),
                    "self_cpu_time_us": float(event.self_cpu_time_total),
                    "self_device_time_us": device_time(event),
                    "cpu_memory_bytes": int(event.cpu_memory_usage),
                    "device_memory_bytes": int(
                        getattr(event, "device_memory_usage", 0)
                    ),
                }
                for event in top
            ],
        }
        summary_path = self.trace_dir / f"rank-{self.rank}-summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return summary
